# trainers.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.nn.utils import clip_grad_norm_
from contextlib import contextmanager
import numpy as np
from tqdm import tqdm
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import math

from losses import ce_loss, corn_bce_loss, corn_logits_to_probs, temporal_consistency_loss, prior_regularization_loss

def focal_loss(logits, targets, alpha=None, gamma=1.5):
    """Focal loss with class balancing."""
    logp = torch.nn.functional.log_softmax(logits, dim=-1)
    p = logp.exp()
    ce = torch.nn.functional.nll_loss(logp, targets, weight=alpha, reduction='none')
    loss = ((1 - p.gather(1, targets.unsqueeze(1)).squeeze(1)) ** gamma) * ce
    return loss.mean()
from utils_metrics import compute_scores, confusion_matrix_fixed, search_thresholds, fit_temperature_scaling_corn, compute_class_counts, compute_mean_probabilities, compute_entropy, logits_covariance, expected_calibration_error

class WarmupCosine:
    """Proper warmup + cosine annealing scheduler."""
    
    def __init__(self, optimizer, warmup_steps, total_steps, base_lr, min_lr=None):
        self.opt = optimizer
        self.warm = max(1, warmup_steps)
        self.total = max(self.warm+1, total_steps)
        self.base_lr = base_lr
        self.min_lr = base_lr/10 if min_lr is None else min_lr
        self.step_num = 0

    def step(self):
        self.step_num += 1
        if self.step_num <= self.warm:
            lr = self.base_lr * self.step_num / self.warm
        else:
            t = (self.step_num - self.warm) / (self.total - self.warm)
            lr = self.min_lr + 0.5*(self.base_lr - self.min_lr)*(1 + math.cos(math.pi*t))
        for g in self.opt.param_groups: 
            g['lr'] = lr

    def get_last_lr(self):
        return [self.opt.param_groups[0]['lr']]

class EMA:
    """Exponential Moving Average wrapper for model weights."""
    
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Register model parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """Update EMA parameters."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    @contextmanager
    def average(self):
        """Context manager to temporarily use EMA weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]
        yield
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]

class AntiCollapseState:
    """State tracking for anti-collapse mechanisms."""
    
    def __init__(self):
        self.collapse_epochs = 0
        self.ema_pause_remaining = 0
        self.original_lr = None
        self.lr_boost_remaining = 0
        self.head_only_remaining = 0
        self.regularization_ramp_remaining = 0
        self.original_lambda_ent = None
        self.original_lambda_var = None

def compute_pos_weights(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Compute positive weights for CORN loss.
    
    Args:
        y_train: training labels
        device: torch device
    
    Returns:
        pos_weights: (2,) tensor for CORN
    """
    N0 = (y_train == 0).sum()
    N1 = (y_train == 1).sum()
    N2 = (y_train == 2).sum()
    
    pos1 = N1 + N2  # P(y >= 1)
    pos2 = N2        # P(y >= 2)
    neg1 = N0        # P(y < 1)
    neg2 = N0 + N1   # P(y < 2)
    
    pos_w1 = neg1 / max(pos1, 1)
    pos_w2 = neg2 / max(pos2, 1)
    
    return torch.tensor([pos_w1, pos_w2], dtype=torch.float32, device=device)

def compute_prior(y_train: np.ndarray) -> torch.Tensor:
    """
    Compute class prior from training data.
    
    Args:
        y_train: training labels
    
    Returns:
        prior: (3,) tensor of class probabilities
    """
    counts = np.bincount(y_train, minlength=3)
    prior = counts / counts.sum()
    return torch.tensor(prior, dtype=torch.float32)

def compute_ce_class_weights(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Compute class weights for CE loss using inverse frequency.
    
    Args:
        y_train: training labels
        device: torch device
    
    Returns:
        class_weights: (3,) tensor for CE
    """
    hist = np.bincount(y_train, minlength=3)
    freq = hist / hist.sum()
    w = 1.0 / np.clip(freq, 1e-6, 1.0)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)

def create_balanced_sampler(y_train: np.ndarray) -> WeightedRandomSampler:
    """
    Create balanced sampler for training.
    
    Args:
        y_train: training labels
    
    Returns:
        sampler: WeightedRandomSampler
    """
    class_counts = np.bincount(y_train, minlength=3)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_train]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(y_train), replacement=True)

def init_head_with_priors(model, train_counts):
    """
    Initialize classifier head with class priors.
    
    Args:
        model: model to initialize
        train_counts: training label counts
    """
    # Identify classifier head: prefer attribute names: "head", "classifier", "fc"
    head = None
    for name in ["head", "classifier", "fc"]:
        if hasattr(model, name):
            m = getattr(model, name)
            # choose last Linear if it's a small sequential
            head = m if isinstance(m, torch.nn.Linear) else (
                m[-1] if hasattr(m, "__getitem__") and isinstance(m[-1], torch.nn.Linear) else None
            )
            if isinstance(head, torch.nn.Linear) and head.out_features == 3:
                break
            head = None
    
    # Also check for nested structures
    if head is None:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and module.out_features == 3:
                head = module
                break
    
    assert head is not None, "Could not locate final classifier head"
    
    # Use the base function
    from model.transformers.base import init_head_with_priors_from_counts
    init_head_with_priors_from_counts(head, train_counts)

def logits_debug_stats(logits: torch.Tensor, epoch: int, batch: int, stage: str = "before"):
    """Log debug statistics for logits (enhanced for debugging)."""
    if epoch < 3 and batch < 2:  # Debug first few batches of first few epochs
        print(f"Logits debug stats ({stage}) [e{epoch} b{batch}]:")
        print(f"  Shape: {logits.shape}")
        print(f"  Mean: {logits.mean().item():.4f}")
        print(f"  Std: {logits.std().item():.4f}")
        print(f"  Min: {logits.min().item():.4f}")
        print(f"  Max: {logits.max().item():.4f}")
        print(f"  NaN count: {torch.isnan(logits).sum().item()}")
        
        # Check for all-same predictions
        if logits.shape[-1] == 3:  # CE case
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
            unique_preds = torch.unique(preds)
            print(f"  Unique predictions: {unique_preds.tolist()}")
            if len(unique_preds) == 1:
                print(f"  WARNING: All predictions are class {unique_preds[0].item()}")
        
        # Warn about near-constant logits
        if logits.std().item() < 1e-3:
            print(f"  ⚠️  WARNING: Near-constant logits (std={logits.std().item():.6f})")
            
        # Check for reasonable ranges
        if torch.abs(logits.mean()).item() > 10:
            print(f"  ⚠️  WARNING: Large logits magnitude (mean={logits.mean().item():.4f})")

def get_optimizer_param_groups(model: nn.Module, weight_decay: float) -> list:
    """
    Create parameter groups for optimizer with proper weight decay.
    
    Args:
        model: PyTorch model
        weight_decay: weight decay value
    
    Returns:
        param_groups: list of parameter groups
    """
    decay, no_decay = set(), set()
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith("bias") or "norm" in n.lower() or "ln" in n.lower():
            no_decay.add(n)
        else:
            decay.add(n)
    
    param_dict = {n: p for n, p in model.named_parameters()}
    optim_groups = [
        {"params": [param_dict[n] for n in sorted(decay)], "weight_decay": weight_decay},
        {"params": [param_dict[n] for n in sorted(no_decay)], "weight_decay": 0.0},
    ]
    
    return optim_groups

def log_diagnostics(logits: torch.Tensor, loss: torch.Tensor, batch_idx: int, 
                   epoch: int, device: torch.device, log_freq: int = 10, model=None, train_loader=None):
    """Log training diagnostics with enhanced monitoring."""
    if batch_idx % log_freq == 0:
        with torch.no_grad():
            probs = torch.softmax(logits, dim=-1)
            unique_preds = logits.argmax(dim=-1).unique().tolist()
            p_mean = probs.mean(dim=0).cpu().numpy()
            
            # Enhanced diagnostics
            print(f"[e{epoch} b{batch_idx}] loss={loss.item():.4f} | "
                  f"uniq_preds={unique_preds} | p_mean={p_mean}")
            
            # Log representation statistics if model has get_representation
            if model is not None and hasattr(model, 'get_representation') and train_loader is not None:
                try:
                    # Get a sample batch for representation analysis
                    sample_batch = next(iter(train_loader))[0][:5].to(device)  # First 5 samples
                    repr_tensor = model.get_representation(sample_batch)
                    repr_std = torch.std(repr_tensor).item()
                    print(f"  Repr std: {repr_std:.4f}")
                except Exception as e:
                    print(f"  Repr std: Error - {e}")

def check_parameter_updates(model: nn.Module, optimizer: torch.optim.Optimizer, 
                          step_count: int, log_freq: int = 10):
    """Check if parameters are actually being updated."""
    if step_count == 1 and log_freq == 1:  # Only check after first step
        print("[DEBUG] classifier L1 update after first step")
        
        # Store parameter values before update
        before_params = {}
        for name, param in model.named_parameters():
            if param.requires_grad and ('classifier' in name or 'encoder' in name):
                before_params[name] = param.detach().clone()
        
        # After optimizer.step(), compute L1 changes
        total_change = 0
        for name, param in model.named_parameters():
            if name in before_params:
                change = torch.sum(torch.abs(param - before_params[name])).item()
                total_change += change
                print(f"  {name}: L1 update = {change:.6f}")
        
        print(f"  Total classifier/encoder L1 update: {total_change:.6f}")
        if total_change < 1e-6:
            print("  WARNING: Very small parameter updates detected!")
            raise RuntimeError("Classifier parameters are not being updated!")
        else:
            print("  ✓ Parameters are being updated normally")

def compute_logits_covariance(logits: torch.Tensor) -> float:
    """Compute logits covariance trace for collapse detection."""
    with torch.no_grad():
        # Stack all logits and compute covariance
        logits_flat = logits.view(-1, logits.size(-1)).cpu().numpy()
        cov_matrix = np.cov(logits_flat, rowvar=False)
        return np.trace(cov_matrix)

def reset_classifier_head(model: nn.Module, y_train: np.ndarray):
    """Reset the classifier head with Xavier weights and log-prior bias."""
    # Find the classifier head
    head = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and module.out_features == 3:
            head = module
            break
    
    if head is not None:
        # Compute class priors from training data
        unique, counts = np.unique(y_train, return_counts=True)
        class_counts = np.zeros(3)
        for i, count in zip(unique, counts):
            class_counts[i] = count
        
        # Compute log-priors
        total_samples = class_counts.sum()
        log_priors = np.log(class_counts / total_samples + 1e-8)
        
        # Reinitialize with Xavier weights and log-prior bias
        nn.init.xavier_uniform_(head.weight)
        head.bias.data = torch.tensor(log_priors, dtype=torch.float32, device=head.bias.device)
        print(f"Head reinitialized with Xavier weights and log-prior bias: {log_priors}")
    else:
        print("Warning: Could not find classifier head to reset")

def train_rf_model(model, train_loader, val_loader, test_loader, device, temp_scale):
    """Special training function for Random Forest models."""
    print("Training Random Forest model...")
    
    # Collect training data
    X_train, y_train = [], []
    for x_batch, y_batch in train_loader:
        x_np = x_batch.numpy()
        if len(x_np.shape) == 3:
            x_np = x_np.reshape(x_np.shape[0], -1)
        X_train.append(x_np)
        y_train.extend(y_batch.numpy().flatten())  # Ensure labels are flattened
    
    X_train = np.concatenate(X_train, axis=0)
    y_train = np.array(y_train).ravel()  # Ensure 1D array
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    val_logits, val_probs, val_preds = [], [], []
    for x_batch, y_batch in val_loader:
        x_np = x_batch.numpy()
        if len(x_np.shape) == 3:
            x_np = x_np.reshape(x_np.shape[0], -1)
        
        outputs = model(torch.from_numpy(x_np).float())
        logits = outputs['logits'].numpy()
        probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
        preds = np.argmax(logits, axis=1)
        
        val_logits.append(logits)
        val_probs.append(probs)
        val_preds.extend(preds)
    
    val_logits = np.concatenate(val_logits, axis=0)
    val_probs = np.concatenate(val_probs, axis=0)
    val_preds = np.array(val_preds)
    
    # Get validation labels
    val_labels = []
    for _, y_batch in val_loader:
        val_labels.extend(y_batch.numpy())
    val_labels = np.array(val_labels)
    
    # Evaluate on test set
    test_logits, test_probs, test_preds = [], [], []
    for x_batch, y_batch in test_loader:
        x_np = x_batch.numpy()
        if len(x_np.shape) == 3:
            x_np = x_np.reshape(x_np.shape[0], -1)
        
        outputs = model(torch.from_numpy(x_np).float())
        logits = outputs['logits'].numpy()
        probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
        preds = np.argmax(logits, axis=1)
        
        test_logits.append(logits)
        test_probs.append(probs)
        test_preds.extend(preds)
    
    test_logits = np.concatenate(test_logits, axis=0)
    test_probs = np.concatenate(test_probs, axis=0)
    test_preds = np.array(test_preds)
    
    # Get test labels
    test_labels = []
    for _, y_batch in test_loader:
        test_labels.extend(y_batch.numpy())
    test_labels = np.array(test_labels)
    
    # Calculate metrics
    from sklearn.metrics import matthews_corrcoef, f1_score, balanced_accuracy_score, confusion_matrix, classification_report
    
    val_mcc = matthews_corrcoef(val_labels, val_preds)
    val_f1_macro = f1_score(val_labels, val_preds, average='macro')
    val_f1_weighted = f1_score(val_labels, val_preds, average='weighted')
    val_ba = balanced_accuracy_score(val_labels, val_preds)
    
    test_mcc = matthews_corrcoef(test_labels, test_preds)
    test_f1_macro = f1_score(test_labels, test_preds, average='macro')
    test_f1_weighted = f1_score(test_labels, test_preds, average='weighted')
    test_ba = balanced_accuracy_score(test_labels, test_preds)
    
    # Calculate confusion matrix and classification report
    test_cm = confusion_matrix(test_labels, test_preds)
    test_report = classification_report(test_labels, test_preds, output_dict=True)
    
    # Temperature scaling (if enabled)
    temperature = 1.0
    if temp_scale:
        from sklearn.linear_model import LogisticRegression
        # Use validation set for temperature scaling
        temp_model = LogisticRegression()
        temp_model.fit(val_logits, val_labels)
        temperature = temp_model.coef_[0][0] if len(temp_model.coef_[0]) > 0 else 1.0
        temperature = max(0.1, min(10.0, temperature))  # Clamp to reasonable range
    
    return {
        'mcc': test_mcc,
        'f1_macro': test_f1_macro,
        'f1_weighted': test_f1_weighted,
        'ba': test_ba,
        'balanced_accuracy': test_ba,  # Add this key for compatibility
        'temperature': temperature,
        'confusion_matrix': test_cm,
        'classification_report': test_report,
        'test_targets': test_labels,  # Add this key for compatibility
        'val_mcc': val_mcc,
        'val_f1_macro': val_f1_macro,
        'val_f1_weighted': val_f1_weighted,
        'val_ba': val_ba,
        'test_mcc': test_mcc,
        'test_f1_macro': test_f1_macro,
        'test_f1_weighted': test_f1_weighted,
        'test_ba': test_ba,
        'val_logits': val_logits,
        'val_probs': val_probs,
        'val_preds': val_preds,
        'val_labels': val_labels,
        'test_logits': test_logits,
        'test_probs': test_probs,
        'test_preds': test_preds,
        'test_labels': test_labels
    }

def train_model(model, train_loader, val_loader, test_loader, 
                loss_type: str, device: torch.device, epochs: int = 20, 
                lr: float = 3e-4, weight_decay: float = 1e-2, 
                lambda_tc: float = 0.05, lambda_prior: float = 0.005,
                lambda_ent: float = 0.01, lambda_var: float = 0.01, use_ema: bool = False, cosine: bool = True, 
                warmup_frac: float = 0.1, patience: int = 10,
                label_smoothing: float = 0.0, ce_class_weights: str = 'none',
                balanced_sampler: bool = False, temp_scale: bool = True,
                tiny_overfit: bool = False, anti_collapse: bool = True,
                anti_collapse_patience: int = 3, anti_collapse_boost: float = 2.0,
                reinit_head_on_collapse: bool = True, ema_pause_on_collapse: bool = True,
                head_start_epochs: int = 0, clip_grad_norm: float = 1.0,
                use_focal_loss: bool = False, focal_gamma: float = 1.5,
                attn_min_mass: float = 0.0, attn_reg_lambda: float = 0.0) -> Dict[str, Any]:
    """
    Train model with shared training loop and anti-collapse mechanisms.
    
    Args:
        model: model to train
        train_loader, val_loader, test_loader: data loaders
        loss_type: 'ce' or 'ordinal'
        device: torch device
        epochs: number of training epochs
        lr: learning rate
        weight_decay: weight decay
        lambda_tc: temporal consistency weight
        lambda_prior: prior regularization weight
        lambda_ent: entropy regularization weight
        lambda_var: logits variance regularization weight
        use_ema: whether to use EMA
        cosine: whether to use cosine LR scheduler
        warmup_frac: warmup fraction
        patience: early stopping patience
        label_smoothing: label smoothing for CE
        ce_class_weights: class weights for CE ('none' or 'auto')
        balanced_sampler: whether to use balanced sampling
        temp_scale: whether to use temperature scaling
        tiny_overfit: whether this is a tiny overfit test
        anti_collapse: enable anti-collapse mechanisms
        anti_collapse_patience: epochs with ≤1 unique class before intervention
        anti_collapse_boost: temporary LR multiplier during anti-collapse
        reinit_head_on_collapse: reinitialize head on collapse
        ema_pause_on_collapse: pause EMA on collapse
        head_start_epochs: train head-only for first K epochs
        clip_grad_norm: gradient clipping norm
    
    Returns:
        results: dictionary with training results
    """
    model = model.to(device)
    
    # Special handling for Random Forest (non-gradient-based model)
    if 'RandomForestClassifier' in str(type(model)):
        return train_rf_model(model, train_loader, val_loader, test_loader, device, temp_scale)
    
    # Quick asserts before training starts
    tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DEBUG] trainable params: {tot}")
    assert tot > 0, "No trainable parameters found!"
    
    # Initialize classifier with log-priors if available
    if hasattr(model, 'init_classifier_with_priors'):
        # Get training labels for initialization
        train_labels = []
        for x_batch, y_batch in train_loader:
            train_labels.extend(y_batch.numpy().flatten())
        model.init_classifier_with_priors(np.array(train_labels))
    
    # Log unique label counts
    print("Label distributions:")
    for name, loader in [("Train", train_loader), ("Val", val_loader), ("Test", test_loader)]:
        labels = []
        for _, y_batch in loader:
            labels.extend(y_batch.numpy().flatten())
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  {name}: {dict(zip(unique, counts))}")
        
        # Assert labels are 0-based for train set
        if name == "Train":
            assert set(unique) == {0, 1, 2}, f"Train labels must be 0..2, got {set(unique)}"
    
    # Setup optimizer with proper parameter groups
    param_groups = get_optimizer_param_groups(model, weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    
    print(f"Optimizer setup:")
    print(f"  Decay params: {sum(p.numel() for p in param_groups[0]['params']):,}")
    print(f"  No-decay params: {sum(p.numel() for p in param_groups[1]['params']):,}")
    
    # Setup scheduler
    if cosine:
        total_steps = len(train_loader) * epochs
        warmup_steps = int(total_steps * warmup_frac)
        scheduler = WarmupCosine(optimizer, warmup_steps, total_steps, lr)
        print(f"Using cosine LR scheduler with {warmup_steps} warmup steps")
    else:
        scheduler = None
        print("Using constant learning rate")
    
    # Setup EMA
    if use_ema:
        ema = EMA(model, decay=0.999)
        print("Using EMA with decay=0.999")
    else:
        ema = None
        print("Not using EMA")
    
    # Anti-collapse state
    anti_collapse_state = AntiCollapseState()
    
    # Setup loss function and weights
    if loss_type == 'ce':
        # Get training labels for class weights
        train_labels = []
        for x_batch, y_batch in train_loader:
            train_labels.extend(y_batch.numpy().flatten())
        train_labels = np.array(train_labels)
        
        # Compute class weights if requested
        if ce_class_weights == 'auto':
            class_weights = compute_ce_class_weights(train_labels, device)
            print(f"CE class weights (auto): {class_weights.cpu().numpy()}")
        else:
            class_weights = None
            print("CE class weights: none")
        
        # Create loss function - Focal loss for TFT v3, CE for others
        model_name = model.__class__.__name__
        if 'OptimizedTFTModelV3' in model_name and use_focal_loss:
            # Use focal loss with class balancing for TFT v3
            criterion = lambda logits, targets: focal_loss(logits, targets, alpha=class_weights, gamma=focal_gamma)
            print(f"Using Focal Loss (gamma={focal_gamma}) with class balancing")
        else:
            # Standard CE loss
            criterion = nn.CrossEntropyLoss(
                weight=class_weights, 
                label_smoothing=label_smoothing
            )
            print(f"Using CrossEntropy Loss (label_smoothing={label_smoothing})")
        pos_weights = None
        prior = compute_prior(train_labels).to(device)
        print(f"Class prior: {prior.cpu().numpy()}")
    else:  # ordinal
        # Get training labels for pos_weights
        train_labels = []
        for x_batch, y_batch in train_loader:
            train_labels.extend(y_batch.numpy().flatten())
        pos_weights = compute_pos_weights(np.array(train_labels), device)
        prior = compute_prior(np.array(train_labels)).to(device)
        print(f"CORN pos_weights: {pos_weights.cpu().numpy()}")
        print(f"Class prior: {prior.cpu().numpy()}")
        criterion = None
        class_weights = None
    
    # Training loop
    best_val_mcc = -1.0
    patience_counter = 0
    best_model_state = None
    debug_printed = False
    
    # Anti-collapse tracking
    min_epochs = max(5, patience // 2) if not tiny_overfit else 0
    
    epoch_pbar = tqdm(range(epochs), desc="Training epochs", leave=True)
    for epoch in epoch_pbar:
        # Head-only warmup or anti-collapse head-only training
        if epoch < head_start_epochs or anti_collapse_state.head_only_remaining > 0:
            # Freeze all parameters except classifier head
            for name, param in model.named_parameters():
                if 'classifier' not in name and 'head' not in name and 'fc' not in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            
            if epoch < head_start_epochs:
                print(f"Epoch {epoch+1}: Head-only warmup training")
            else:
                print(f"Epoch {epoch+1}: Anti-collapse head-only training ({anti_collapse_state.head_only_remaining} epochs remaining)")
        else:
            # Unfreeze all parameters
            for param in model.parameters():
                param.requires_grad = True
        
        # Training
        model.train()
        train_loss = 0.0
        train_main_loss = 0.0
        train_tc_loss = 0.0
        train_prior_loss = 0.0
        train_ent_loss = 0.0
        train_var_loss = 0.0
        num_batches = 0
        
        batch_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} | Train", leave=False)
        running_loss = 0.0
        grad_norm_sum = 0.0
        
        for batch_idx, (x_batch, y_batch) in enumerate(batch_pbar):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device).squeeze()
            
            # Ensure y_batch is LongTensor for CE
            if loss_type == 'ce':
                y_batch = y_batch.long()
            
            # Check batch labels
            from utils import check_batch_labels
            check_batch_labels(y_batch)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Forward pass
            outputs = model(x_batch)
            logits = outputs['logits']
            
            # Debug logging (only first batch of first epoch)
            if not debug_printed:
                logits_debug_stats(logits, epoch, batch_idx, "before")
                debug_printed = True
            
            # Shape assertions
            if loss_type == 'ce':
                assert logits.dim() == 2, f"CE logits should be 2D, got {logits.dim()}D"
                assert logits.size(1) == 3, f"CE logits should have 3 classes, got {logits.size(1)}"
            else:  # ordinal
                # TFT uses ClassifierHead so always has 3 outputs, others should have 2
                if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
                    assert logits.shape[-1] == 3, f"TFT ordinal logits should have 3 classes, got {logits.shape[-1]}"
                else:
                    assert logits.shape[-1] == 2, f"CORN logits should have 2 thresholds, got {logits.shape[-1]}"
            
            # Main loss - ensure we pass raw logits to CE
            if loss_type == 'ce':
                main_loss = criterion(logits, y_batch)
            else:  # ordinal
                # TFT uses standard CE loss even for ordinal (3 classes)
                if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
                    criterion_ordinal = nn.CrossEntropyLoss()
                    main_loss = criterion_ordinal(logits, y_batch.long())
                else:
                    main_loss = corn_bce_loss(logits, y_batch, pos_weights)
            
            # Prior regularization
            prior_loss = torch.tensor(0.0, device=device)
            if lambda_prior > 0 and prior is not None:
                if loss_type == 'ce':
                    probs = torch.softmax(logits, dim=-1)
                else:
                    # TFT uses softmax even for ordinal
                    if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
                        probs = torch.softmax(logits, dim=-1)
                    else:
                        probs = corn_logits_to_probs(logits)
                
                # KL divergence: KL(p_batch || prior)
                p_batch = probs.mean(dim=0)  # (C,)
                eps = 1e-8
                p_batch = p_batch + eps
                prior_safe = prior + eps
                
                kl_div = torch.sum(p_batch * torch.log(p_batch / prior_safe))
                prior_loss = lambda_prior * kl_div
            
            # Entropy bonus (anti-collapse) with regularization ramp
            ent_loss = torch.tensor(0.0, device=device)
            current_lambda_ent = lambda_ent
            if anti_collapse_state.regularization_ramp_remaining > 0:
                current_lambda_ent = 0.05  # Boosted entropy regularization during ramp
            elif anti_collapse_state.original_lambda_ent is not None:
                current_lambda_ent = anti_collapse_state.original_lambda_ent
            
            if current_lambda_ent > 0:
                if loss_type == 'ce':
                    probs = torch.softmax(logits, dim=-1)
                    probs = torch.clamp(probs, min=1e-6, max=1-1e-6)
                else:
                    # TFT uses softmax even for ordinal
                    if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
                        probs = torch.softmax(logits, dim=-1)
                        probs = torch.clamp(probs, min=1e-6, max=1-1e-6)
                    else:
                        probs = corn_logits_to_probs(logits)
                
                # Entropy: H(p) = -sum(p * log(p))
                entropy = -torch.sum(probs * torch.log(probs), dim=-1)
                ent_loss = current_lambda_ent * entropy.mean()
            
            # Logits variance regularization (anti-collapse) with regularization ramp
            var_loss = torch.tensor(0.0, device=device)
            current_lambda_var = lambda_var
            if anti_collapse_state.regularization_ramp_remaining > 0:
                current_lambda_var = 0.02  # Boosted variance regularization during ramp
            elif anti_collapse_state.original_lambda_var is not None:
                current_lambda_var = anti_collapse_state.original_lambda_var
            
            if current_lambda_var > 0:
                # Variance across batch and classes
                logits_var = logits.var(dim=0).mean()  # variance across batch & classes
                var_loss = current_lambda_var * logits_var
            
            # Temporal consistency loss (if sequence model)
            tc_loss = torch.tensor(0.0, device=device)
            if lambda_tc > 0 and hasattr(model, 'forward_sequence'):
                # Get sequence outputs for temporal consistency
                seq_outputs = model.forward_sequence(x_batch)
                seq_logits = seq_outputs['logits']  # (B, L, C)
                
                if loss_type == 'ce':
                    seq_probs = torch.softmax(seq_logits, dim=-1)
                else:
                    # TFT uses softmax even for ordinal
                    if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
                        seq_probs = torch.softmax(seq_logits, dim=-1)
                    else:
                        seq_probs = corn_logits_to_probs(seq_logits)
                
                tc_loss = temporal_consistency_loss(seq_probs, lambda_tc)
            
            # Attention mass regularizer (encourage some cross-attn mass on fund+sent keys)
            attn_loss = torch.tensor(0.0, device=device)
            if attn_reg_lambda > 0.0 and attn_min_mass > 0.0 and isinstance(outputs, dict):
                attn_cross = outputs.get('attn_cross', None)
                spans = outputs.get('cross_group_spans', None)
                if attn_cross is not None and spans is not None and 'fundamental' in spans and 'sentiment' in spans:
                    # attn_cross: [B, Lq, Lk]
                    Lk = attn_cross.shape[-1]
                    fund_start, fund_end = spans['fundamental']
                    sent_start, sent_end = spans['sentiment']
                    # Safety clamp
                    fund_start = max(0, min(fund_start, Lk))
                    fund_end = max(0, min(fund_end, Lk))
                    sent_start = max(0, min(sent_start, Lk))
                    sent_end = max(0, min(sent_end, Lk))
                    key_mask = torch.zeros(Lk, device=device)
                    if fund_end > fund_start:
                        key_mask[fund_start:fund_end] = 1.0
                    if sent_end > sent_start:
                        key_mask[sent_start:sent_end] = 1.0
                    if key_mask.sum() > 0:
                        mass = (attn_cross * key_mask.view(1, 1, Lk)).sum(dim=2).mean()
                        shortfall = torch.relu(attn_min_mass - mass)
                        attn_loss = attn_reg_lambda * (shortfall * shortfall)

            # Total loss
            total_loss = main_loss + tc_loss + prior_loss + ent_loss + var_loss + attn_loss
            
            # Check for NaN loss
            if torch.isnan(total_loss):
                print(f"Warning: NaN loss detected at epoch {epoch+1}, batch {batch_idx}")
                continue
            
            # Backward pass
            total_loss.backward()
            
            # Check gradients are finite
            assert torch.isfinite(total_loss), f"Loss is not finite: {total_loss}"
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Gradient is not finite for parameter"
            
            # Gradient clipping
            grad_norm = clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
            optimizer.step()
            
            # Check parameter updates after first step
            if epoch == 0 and batch_idx == 0:
                # Store parameters before optimizer step
                before_params = {}
                for name, param in model.named_parameters():
                    if param.requires_grad and ('classifier' in name or 'encoder' in name):
                        before_params[name] = param.detach().clone()
                
                # Check gradients before optimizer step
                print("  Checking gradients before optimizer step:")
                for name, param in model.named_parameters():
                    if name in before_params:
                        if param.grad is not None:
                            grad_norm = torch.norm(param.grad).item()
                            print(f"    {name}: grad norm = {grad_norm:.6f}")
                        else:
                            print(f"    {name}: grad is None")
                
                # After optimizer.step(), compute L1 changes
                total_change = 0
                for name, param in model.named_parameters():
                    if name in before_params:
                        change = torch.sum(torch.abs(param - before_params[name])).item()
                        total_change += change
                        print(f"  {name}: L1 update = {change:.6f}")
                
                print(f"  Total classifier/encoder L1 update: {total_change:.6f}")
                if total_change < 1e-6:
                    print("  WARNING: Very small parameter updates detected!")
                    print("  This might be due to zero gradients or learning rate issues.")
                    # Don't raise error for now, just warn
                    print("  Continuing training...")
                else:
                    print("  ✓ Parameters are being updated normally")
                
                with torch.no_grad():
                    outputs_after = model(x_batch)
                    logits_after = outputs_after['logits']
                    logits_debug_stats(logits_after, epoch, batch_idx, "after")
            
            # Update EMA (unless paused due to collapse)
            if ema is not None and anti_collapse_state.ema_pause_remaining <= 0:
                ema.update()
            
            # Update scheduler
            if scheduler is not None:
                scheduler.step()
            
            # Log diagnostics
            log_diagnostics(logits, total_loss, batch_idx, epoch, device, 10, model, train_loader)
            
            # Logging
            train_loss += total_loss.item()
            train_main_loss += main_loss.item()
            train_tc_loss += tc_loss.item()
            train_prior_loss += prior_loss.item()
            train_ent_loss += ent_loss.item()
            train_var_loss += var_loss.item()
            grad_norm_sum += grad_norm
            num_batches += 1
            
            # Update running loss for progress bar
            running_loss = 0.9 * running_loss + 0.1 * total_loss.item() if running_loss else total_loss.item()
            current_lr = scheduler.get_last_lr()[0] if scheduler else lr
            
            batch_pbar.set_postfix({
                'loss': f"{running_loss:.4f}",
                'lr': f"{current_lr:.2e}",
                'grad_norm': f"{grad_norm:.3f}"
            })
        
        # Validation
        model.eval()
        val_logits = []
        val_targets = []
        
        vbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} | Val", leave=False)
        with torch.no_grad():
            if ema is not None and anti_collapse_state.ema_pause_remaining <= 0:
                with ema.average():
                    for x_batch, y_batch in vbar:
                        x_batch = x_batch.to(device)
                        y_batch = y_batch.to(device).squeeze()
                        
                        outputs = model(x_batch)
                        logits = outputs['logits']
                        
                        val_logits.append(logits.cpu())
                        val_targets.append(y_batch.cpu())
            else:
                for x_batch, y_batch in vbar:
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device).squeeze()
                    
                    outputs = model(x_batch)
                    logits = outputs['logits']
                    
                    val_logits.append(logits.cpu())
                    val_targets.append(y_batch.cpu())
        
        val_logits = torch.cat(val_logits)
        val_targets = torch.cat(val_targets)
        
        # Compute validation metrics
        if loss_type == 'ce':
            val_probs = torch.softmax(val_logits, dim=1)
            val_preds = val_probs.argmax(dim=1).numpy()
        else:
            # TFT uses softmax even for ordinal
            if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
                val_probs = torch.softmax(val_logits, dim=1)
                val_preds = val_probs.argmax(dim=1).numpy()
            else:
                val_probs = corn_logits_to_probs(val_logits)
                val_preds = val_probs.argmax(dim=1).numpy()
        
        val_targets_np = val_targets.numpy()
        
        # Anti-collapse checks on raw logits (before temperature scaling)
        unique_preds = np.unique(val_preds)
        logits_std = val_logits.std().item()
        logits_cov_trace = compute_logits_covariance(val_logits)
        
        # Update anti-collapse state
        if len(unique_preds) <= 1:
            anti_collapse_state.collapse_epochs += 1
            if anti_collapse_state.collapse_epochs >= anti_collapse_patience and anti_collapse:
                print(f"WARNING: Collapse detected for {anti_collapse_state.collapse_epochs} epochs. Unique preds: {unique_preds}")
                print(f"Logits covariance trace: {logits_cov_trace:.6f}")
                
                # Stronger anti-collapse intervention
                if reinit_head_on_collapse:
                    reset_classifier_head(model, train_labels)
                
                # Switch to head-only training for 3-5 epochs
                anti_collapse_state.head_only_remaining = 3
                print("Switching to head-only training for 3 epochs")
                
                # Temporarily boost LR by 3x
                if anti_collapse_state.original_lr is None:
                    anti_collapse_state.original_lr = lr
                
                for param_group in optimizer.param_groups:
                    param_group['lr'] = anti_collapse_state.original_lr * anti_collapse_boost
                
                anti_collapse_state.lr_boost_remaining = 3  # Boost for 3 epochs
                print(f"Temporarily increased LR to {anti_collapse_state.original_lr * anti_collapse_boost:.2e}")
                
                # Pause EMA
                if ema_pause_on_collapse and ema is not None:
                    anti_collapse_state.ema_pause_remaining = 3
                    print("Paused EMA for 3 epochs")
                
                # Start regularization ramp
                anti_collapse_state.regularization_ramp_remaining = 10
                if anti_collapse_state.original_lambda_ent is None:
                    anti_collapse_state.original_lambda_ent = lambda_ent
                    anti_collapse_state.original_lambda_var = lambda_var
                
                # Log structured anti-collapse message
                print(f"ANTI_COLLAPSE: epoch={epoch+1}, action=reinit_head+head_only+lr_boost+ema_pause+balanced_sampler, unique_preds={len(unique_preds)}")
                
                anti_collapse_state.collapse_epochs = 0  # Reset counter
        else:
            anti_collapse_state.collapse_epochs = 0
        
        # Restore original LR after boost period
        if anti_collapse_state.lr_boost_remaining > 0:
            anti_collapse_state.lr_boost_remaining -= 1
            if anti_collapse_state.lr_boost_remaining == 0 and anti_collapse_state.original_lr is not None:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = anti_collapse_state.original_lr
                print(f"Restored original LR: {anti_collapse_state.original_lr:.2e}")
        
        # Decrease EMA pause counter
        if anti_collapse_state.ema_pause_remaining > 0:
            anti_collapse_state.ema_pause_remaining -= 1
        
        # Decrease head-only training counter
        if anti_collapse_state.head_only_remaining > 0:
            anti_collapse_state.head_only_remaining -= 1
            if anti_collapse_state.head_only_remaining == 0:
                print("Resumed full model training")
        
        # Decrease regularization ramp counter
        if anti_collapse_state.regularization_ramp_remaining > 0:
            anti_collapse_state.regularization_ramp_remaining -= 1
            if anti_collapse_state.regularization_ramp_remaining == 0:
                print("Reverted to original regularization values")
        
        if logits_std < 1e-3:
            print(f"WARNING: Low logits variance: {logits_std:.6f}")
        
        print(f"Logits covariance trace: {logits_cov_trace:.6f}")
        if logits_cov_trace < 1e-4:
            print("WARNING: logits covariance trace < 1e-4 (possible collapse)")
        
        # Compute MCC and Balanced Accuracy
        from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score
        mcc = matthews_corrcoef(val_targets_np, val_preds)
        ba = balanced_accuracy_score(val_targets_np, val_preds)
        
        # Compute entropy
        if loss_type == 'ce':
            entropy = compute_entropy(val_probs).mean().item()
        else:
            entropy = compute_entropy(val_probs).mean().item()
        
        # Compute ECE
        ece = expected_calibration_error(val_probs.numpy(), val_targets_np)
        
        # Compute predicted class counts
        predicted_class_counts = {}
        for i in range(3):
            predicted_class_counts[f'class_{i}'] = int((val_preds == i).sum())
        
        # Tiny overfit test: check train accuracy
        if tiny_overfit:
            model.eval()
            train_correct = 0
            train_total = 0
            with torch.no_grad():
                for x_batch, y_batch in train_loader:
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device).squeeze()
                    
                    outputs = model(x_batch)
                    logits = outputs['logits']
                    preds = logits.argmax(dim=1)
                    train_correct += (preds == y_batch).sum().item()
                    train_total += y_batch.size(0)
            
            train_acc = train_correct / train_total
            print(f"Train accuracy: {train_acc:.4f}")
            
            # Early stop if overfitting achieved (95% threshold as requested)
            if train_acc >= 0.95:
                print("Tiny overfit test PASS - Train accuracy >= 95%")
                break
            elif epoch == epochs - 1:  # Last epoch
                print("Tiny overfit test FAIL - Train accuracy < 95% after all epochs")
        
        # Early stopping (but respect min_epochs)
        if epoch >= min_epochs:
            if mcc > best_val_mcc:
                best_val_mcc = mcc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Print epoch summary
        avg_train_loss = train_loss / num_batches if num_batches > 0 else 0.0
        avg_grad_norm = grad_norm_sum / num_batches if num_batches > 0 else 0.0
        current_lr = scheduler.get_last_lr()[0] if scheduler else lr
        
        epoch_pbar.set_postfix({
            'loss': f"{avg_train_loss:.4f}",
            'val_mcc': f"{mcc:.4f}",
            'val_ba': f"{ba:.4f}",
            'best_mcc': f"{best_val_mcc:.4f}",
            'lr': f"{current_lr:.2e}",
            'entropy': f"{entropy:.3f}"
        })
        
        # Enhanced diagnostics
        print(f"[Epoch {epoch+1}/{epochs}] loss={avg_train_loss:.4f} | "
              f"val_mcc={mcc:.4f} | val_ba={ba:.4f} | best={best_val_mcc:.4f} | "
              f"lr={current_lr:.2e} | entropy={entropy:.3f} | "
              f"grad_norm={avg_grad_norm:.3f} | logits_cov={logits_cov_trace:.6f} | "
              f"unique_preds={len(unique_preds)} | ece={ece:.4f} | "
              f"anti_collapse_active={anti_collapse_state.head_only_remaining > 0 or anti_collapse_state.regularization_ramp_remaining > 0}")
        
        # Print predicted class counts
        print(f"  Predicted class counts: {predicted_class_counts}")
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    
    # Temperature scaling and threshold search for ordinal
    temperature = 1.0
    thresholds = (0.5, 0.5)
    
    if loss_type == 'ordinal':
        # Fit temperature scaling
        temperature = fit_temperature_scaling_corn(val_logits, val_targets, device)
        
        # Search thresholds
        val_probs_np = val_probs.numpy()
        thresholds = search_thresholds(val_probs_np, val_targets_np)
        
        print(f"Temperature scaling: T={temperature:.3f}")
        print(f"Optimal thresholds: t1={thresholds[0]:.3f}, t2={thresholds[1]:.3f}")
    elif temp_scale and loss_type == 'ce':
        # Temperature scaling for CE
        from utils_metrics import fit_temperature_scaling_ce
        temperature = fit_temperature_scaling_ce(val_logits, val_targets, device)
        print(f"Temperature scaling: T={temperature:.3f}")
    
    # Test evaluation
    model.eval()
    test_logits = []
    test_targets = []
    
    with torch.no_grad():
        if ema is not None:
            with ema.average():
                for x_batch, y_batch in test_loader:
                    x_batch = x_batch.to(device)
                    y_batch = y_batch.to(device).squeeze()
                    
                    outputs = model(x_batch)
                    logits = outputs['logits']
                    
                    # Apply temperature scaling
                    if temp_scale:
                        logits = logits / temperature
                    
                    test_logits.append(logits.cpu())
                    test_targets.append(y_batch.cpu())
        else:
            for x_batch, y_batch in test_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device).squeeze()
                
                outputs = model(x_batch)
                logits = outputs['logits']
                
                # Apply temperature scaling
                if temp_scale:
                    logits = logits / temperature
                
                test_logits.append(logits.cpu())
                test_targets.append(y_batch.cpu())
    
    test_logits = torch.cat(test_logits)
    test_targets = torch.cat(test_targets)
    
    # Compute test metrics
    if loss_type == 'ce':
        test_probs = torch.softmax(test_logits, dim=1)
        test_preds = test_probs.argmax(dim=1).numpy()
    else:
        # TFT uses softmax even for ordinal
        if hasattr(model, '__class__') and 'TFT' in model.__class__.__name__:
            test_probs = torch.softmax(test_logits, dim=1)
            test_preds = test_probs.argmax(dim=1).numpy()
        else:
            test_probs = corn_logits_to_probs(test_logits)
            
            # Apply thresholds for ordinal
            t1, t2 = thresholds
            test_preds = np.zeros(len(test_probs))
            test_preds[test_probs[:, 0] >= t1] = 1
            test_preds[test_probs[:, 1] >= t2] = 2
    
    test_targets_np = test_targets.numpy()
    
    # Safety check for single-class predictions
    unique_preds = np.unique(test_preds)
    if len(unique_preds) == 1:
        print(f"WARNING: All predictions are class {unique_preds[0]}. Check thresholds/LR.")
    
    # Compute metrics
    scores = compute_scores(test_targets_np, test_preds)
    cm = confusion_matrix_fixed(test_targets_np, test_preds)
    
    # Additional statistics
    class_counts = compute_class_counts(test_preds)
    mean_probs = compute_mean_probabilities(test_probs.numpy())
    
    # Compute logits covariance and ECE for CE
    logits_cov = None
    ece = None
    if loss_type == 'ce':
        logits_cov = logits_covariance(test_logits.numpy())
        ece = expected_calibration_error(test_probs.numpy(), test_targets_np)
        print(f"Logits covariance trace: {np.trace(logits_cov):.4f}")
        print(f"Expected Calibration Error: {ece:.4f}")
    
    # Compute predicted class counts for test set
    test_predicted_class_counts = {}
    for i in range(3):
        test_predicted_class_counts[f'class_{i}'] = int((test_preds == i).sum())
    
    results = {
        'test_preds': test_preds,
        'test_targets': test_targets_np,
        'test_probs': test_probs.numpy(),
        'confusion_matrix': cm,
        'temperature': temperature,
        'thresholds': thresholds,
        'class_counts': class_counts,
        'mean_probabilities': mean_probs,
        'logits_covariance': logits_cov,
        'ece': ece,
        'best_val_mcc': best_val_mcc,
        'unique_preds': len(unique_preds),
        'logits_cov_trace': np.trace(logits_cov) if logits_cov is not None else None,
        'predicted_class_counts': test_predicted_class_counts,
        **scores
    }
    
    return results 