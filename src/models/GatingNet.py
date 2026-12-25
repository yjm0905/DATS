
import torch
import torch.nn as nn

class GatingUnit(nn.Module):
    """A gated unit that reuses the output gate logic of an LSTM, returns F = G * C"""
    def __init__(self, feature_dim: int):
        super().__init__()
        
        self.gate_fc = nn.Linear(feature_dim * 2, feature_dim)
        self.cand_fc = nn.Linear(feature_dim * 2, feature_dim)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        
        ab = torch.cat([a, b], dim=-1) # -> [batch, pred_len, 2*dim]
        
        gate = torch.sigmoid(self.gate_fc(ab)) # -> [batch, pred_len, dim]
        
        cand = torch.tanh(self.cand_fc(ab))   # -> [batch, pred_len, dim]
        
        return gate * cand

class Model(nn.Module):
    """
    Receive two prediction sequences, calculate F = G * C, then average F,
    Finally, map it to the range (0, 1) through a sigmoid function to obtain alpha.
    """
    def __init__(self, configs, seq_len: int, pred_len: int):
        """
        
            
        """
        super().__init__()
        feature_dim = configs.enc_in 
        
        self.gating_unit = GatingUnit(feature_dim=feature_dim)
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)     

    def forward(self, pred_a: torch.Tensor, pred_b: torch.Tensor, *args, **kwargs) -> dict:
        """
        Args:
            pred_a (torch.Tensor): (Ŷ_base),  [batch, pred_len, dim].
            pred_b (torch.Tensor): (Ŷ_proactive),  [batch, pred_len, dim].
        """
        gated_features = self.gating_unit(pred_a, pred_b) # -> [batch, pred_len, dim]
        
        intermediate_alpha = gated_features.mean(dim=1).float() # -> [batch, dim]
      
        final_alpha = torch.sigmoid(intermediate_alpha)
        
        return {'a_vector': final_alpha}
    