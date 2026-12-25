import torch
import torch.nn as nn

class Model(nn.Module):
    """
    FutureStream Model
    """
    def __init__(self, configs, seq_len: int, pred_len: int):

        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        dim = configs.enc_in # Obtain the input dimensions from the dataset configuration

        # 1. Concept Extractor (1D Convolution)
        #   Input: [batch, dim, input_len], Output: [batch, dim, input_len]

        self.encoder_c = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=3,
            padding='same' 
        )

        # 2. Future Concept Predictor (GRU)
        #   Takes the last time step of the historical concept sequence as input and predicts the future
        self.meta_forecaster = nn.GRU(
            input_size=dim,
            hidden_size=dim, 
            num_layers=1,
            batch_first=True
        )

        # 3. Context Generator (Fully Connected + Residual)
        #    Maps the pred_len sequence output by GRU back to the input_len sequence
        self.context_gen_fc = nn.Linear(pred_len, seq_len)
        self.context_gen_norm = nn.LayerNorm(dim) 

        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)

            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> dict:
        """
        Args:
            x (torch.Tensor): The original input (X_t), with shape [batch, input_len, dim].
        """
        batch_size, _, dim = x.shape

        # 1. Concept extraction
        #    x -> [batch, dim, input_len]
        c_hist = self.encoder_c(x.permute(0, 2, 1))
        c_hist = c_hist.permute(0, 2, 1) # -> [batch, input_len, dim]

        # 2. Future Concept Prediction
        #    Obtain the last hidden state of the historical concept sequence
        _, h_n_hist = self.meta_forecaster(c_hist) # h_n_hist : [1, batch, dim]
        
        decoder_input = torch.zeros(batch_size, self.pred_len, dim, device=x.device)
        c_fut, _ = self.meta_forecaster(decoder_input, h_n_hist) # -> [batch, pred_len, dim]

        # 3. Context Generation
        #    c_fut -> [batch, dim, pred_len]
        y = self.context_gen_fc(c_fut.permute(0, 2, 1))
        y = y.permute(0, 2, 1) # -> [batch, input_len, dim]
        
        v_context = self.context_gen_norm(y) 

        return {'v_context': v_context}