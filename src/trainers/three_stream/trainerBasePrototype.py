import torch
import torch.nn as nn
from argparse import Namespace
from trainers.trainerBatch import TrainerBatch
from utils.buffer import PrototypeReplayBuffer
import numpy as np
from sklearn.cluster import KMeans
class TrainerBasePrototype(TrainerBatch):
    """
    
    """
    def __init__(self, args: Namespace, main_model: nn.Module):
        super().__init__(args, main_model)

        self.K = args.num_prototypes
        self.d = args.prototype_dim
        self.ema_beta = args.ema_beta
        self.proto_loss_lambda = args.proto_loss_lambda
        self.beta = args.beta
        self.m_base_model = self.main_model 

        # Prototype (Trainable)
        proto_tensor = torch.randn(self.K, self.d, device=self.device)
        self.prototypes = nn.Parameter(proto_tensor, requires_grad=True)

        # Error array (Fixed)
        self.prototype_errors = torch.zeros(self.K, 1, requires_grad=False).to(self.device)
        
        # Feature Projection Layer (Trainable)
        self.pattern_projector = nn.Linear(6, self.d).to(self.device)
        
        # Buffer
        self.buffer = PrototypeReplayBuffer(capacity=args.buffer_capacity)

    def linear_regression_slope(self, time_series: torch.Tensor) -> torch.Tensor:
        n = time_series.shape[1]
        time_steps = torch.arange(n, device=time_series.device, dtype=time_series.dtype).unsqueeze(0)
        mean_t = time_steps.mean()
        mean_y = time_series.mean(dim=1, keepdim=True)
        numerator = torch.sum(time_steps * time_series, dim=1, keepdim=True) - n * mean_t * mean_y
        denominator = torch.sum(time_steps**2) - n * mean_t**2
        return numerator / (denominator + 1e-8)
    
    def init_prototypes_kmeans(self, train_loader):
        """
            Run K-Means using the training data to initialize the prototypes
        """
        print(f">>> Initializing Prototypes with K-Means (K={self.K})...")
        
        collected_patterns = []
       
        num_init_batches = 50 
        
        self.m_base_model.eval() 
        
        with torch.no_grad():
            for i, (batch_x, batch_y, _, _) in enumerate(train_loader):
                if i >= num_init_batches: break
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                
                p = self._get_pattern_vector(batch_x, batch_y)
                collected_patterns.append(p.cpu().numpy())
        
        if len(collected_patterns) == 0:
            print("Warning: No data collected for K-Means initialization.")
            return

        all_patterns = np.concatenate(collected_patterns, axis=0)
        
        kmeans = KMeans(n_clusters=self.K, n_init=10, random_state=42)
        kmeans.fit(all_patterns)
        
        centers = torch.from_numpy(kmeans.cluster_centers_).float().to(self.device)
        
        self.prototypes.data.copy_(centers)
        
        print(f">>> Prototypes initialized with K-Means. Shape: {self.prototypes.shape}")       
                       
    def _get_pattern_vector(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_agg = x.mean(dim=-1)
        y_agg = y.mean(dim=-1)
        
        feat = torch.cat([
            x_agg.mean(dim=1, keepdim=True),
            x_agg.var(dim=1, unbiased=False, keepdim=True),
            self.linear_regression_slope(x_agg),
            y_agg.mean(dim=1, keepdim=True),
            y_agg.var(dim=1, unbiased=False, keepdim=True),
            self.linear_regression_slope(y_agg)
        ], dim=1)

        return self.pattern_projector(feat.to(self.device).float())

    def _find_soft_prototype(self, p_new: torch.Tensor) -> torch.Tensor:
        dists = torch.cdist(p_new, self.prototypes, p=2)**2
        scores = torch.softmax(-dists, dim=1)
        return torch.sum(scores.unsqueeze(-1) * self.prototypes.unsqueeze(0), dim=1)
    
    def _find_closest_prototype(self, p_new: torch.Tensor) -> tuple:
        distances = torch.cdist(p_new, self.prototypes, p=2)
        min_distances, p_match_indices = torch.min(distances, dim=1)
        p_match = self.prototypes[p_match_indices]
        return p_match, p_match_indices, min_distances
    
    def _update_prototype_error(self, p_match_indices: torch.Tensor, new_errors: torch.Tensor):
        with torch.no_grad():
            new_errors = new_errors.flatten()
            current_errors = self.prototype_errors[p_match_indices].flatten()
            updated = self.ema_beta * current_errors + (1 - self.ema_beta) * new_errors
            self.prototype_errors[p_match_indices] = updated.unsqueeze(1)

    def _wisdom_replay_update(self):
        if len(self.buffer) < self.args.wisdom_batch_size:
            return

        # 1. Sampling
        errors = self.prototype_errors.squeeze() + 1e-6
        probs = errors / torch.sum(errors)
        
        # Ablation Experiment 1  ---- w/o adaptive
        # probs = torch.ones_like(self.prototype_errors.squeeze())
        # probs = probs / probs.sum()  
        # Ablation Experiment 1  ---- w/o adaptive

        buffer_ret = self.buffer.weighted_sample(self.args.wisdom_batch_size, probs)
        if buffer_ret is None: return
        
        sampled_tensors, sampled_indices = buffer_ret
        
        X_sample, Y_sample, X_mark_sample, Y_mark_sample = sampled_tensors

        X_sample = X_sample.to(self.device).float()
        Y_sample = Y_sample.to(self.device).float()
        X_mark_sample = X_mark_sample.to(self.device).float()
        Y_mark_sample = Y_mark_sample.to(self.device).float()

    
        outputs = self.mainFFN.ffn(None, X_sample, Y_sample, X_mark_sample, Y_mark_sample, mode='train')
        y_hat_base = outputs['pred']

        if self.args.y_model_main=='FITS':
            lalala = {
                'true': Y_sample,
                'batch_xy': torch.cat([X_sample, Y_sample], dim=1)
            }
            true_y = self.mainFFN.gt4update(lalala)
        else:
            true_y = self.mainFFN.gt4update({'true': Y_sample})

        loss_base = self.criterion(y_hat_base, true_y)

        # 4. Prototype Update
        p_new = self._get_pattern_vector(X_sample, Y_sample)
        p_soft = self._find_soft_prototype(p_new)
        loss_proto = self.criterion(p_soft, p_new)

        total_loss = loss_base  +  loss_proto * self.proto_loss_lambda 

        # 5. Meta Update (Slow Weights)
        theta_before = [p.clone() for p in self.m_base_model.parameters()]

        self.opt['online_wisdom'][0].zero_grad()
        self.opt['online_wisdom'][1].zero_grad()
        total_loss.backward()
        self.opt['online_wisdom'][0].step()
        self.opt['online_wisdom'][1].step()

        
        with torch.no_grad():
            for p, p_old in zip(self.m_base_model.parameters(), theta_before):
                p.data.copy_(p_old + self.beta * (p.data - p_old))

        # 6. Update Errors
        with torch.no_grad():
            # Re-eval current batch error
            out_new = self.mainFFN.ffn(None, X_sample, Y_sample, X_mark_sample, Y_mark_sample, mode='val')
            errs = torch.mean((out_new['pred'] - true_y)**2, dim=[1, 2]).unsqueeze(-1)
            _, match_idx, _ = self._find_closest_prototype(p_new)
            
        self._update_prototype_error(match_idx, errs)