import torch
import torch.nn as nn
from argparse import Namespace
from typing import Any, Dict, List, Optional, Tuple, Sequence
from .trainerBasePrototype import TrainerBasePrototype
from utils.tools import Struct
from data.data_loader import DatasetCustom

class Trainer(TrainerBasePrototype):
    """
        The final implementation of the third-grade online learning framework.
    """
    def __init__(self, args: Namespace, main_model: nn.Module, gating_model: nn.Module, future_model: nn.Module):
        
        super().__init__(args, main_model)
        
        self.m_base_model = self.main_model 
        
        if gating_model is not None:
            gating_configs = Struct(args).dict2attr("gating_model_config")
            self.gating_net = gating_model(
                configs=gating_configs,
                seq_len=args.seq_len,
                pred_len=args.pred_len
            ).to(self.device)
        else:
            self.gating_net = None

        if future_model is not None:
            future_configs = Struct(args).dict2attr("future_model_config")
            self.future_stream_model = future_model(
                configs=future_configs,
                seq_len=args.seq_len,
                pred_len=args.pred_len
            ).to(self.device)
        else:
            self.future_stream_model = None
        
    def _process_one_batch(
        self,
        dataset_object: DatasetCustom,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
        batch_x_mark: torch.Tensor,
        batch_y_mark: torch.Tensor,
        mode: str = 'train',
        context: torch.Tensor = None  
    ) -> Dict[str, torch.Tensor]:
        """
            A unified forward propagation interface ensures that the processing is
            carried out through mainFFN (including normalization and other logical operations)
        """
        main_outputs = self.mainFFN.ffn(
            dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode, context=context
        )
        outputs = main_outputs
        outputs.update({
            'predT': main_outputs['pred'],
            'pred': main_outputs['pred'],
        })
        return outputs

    def _run_prediction_phase(
                    self,
                    dataset_object: DatasetCustom,
                    batch_x: torch.Tensor,
                    batch_y: torch.Tensor,
                    batch_x_mark: torch.Tensor,
                    batch_y_mark: torch.Tensor,
                    mode: str = 'train'
        ) -> Dict:
        """
            Perform the complete three-layer forward propagation to obtain the final prediction.
        """
        batch_x = batch_x.float().to(self.device)
        
        # --- 1. (Base Stream) ---
        outputs_base = self._process_one_batch(dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode)
        y_hat_base = outputs_base['pred']

        # --- 2.  (Proactive Stream) ---
        # 2a. Calculate V_context (the gradient flows through FutureStream)
        v_context_out = self.future_stream_model(batch_x)
        v_context = v_context_out['v_context']

        # 2b. Calculate Proactive predictions
      
        base_requires_grad = [p.requires_grad for p in self.m_base_model.parameters()]
        for p in self.m_base_model.parameters():
            p.requires_grad = False
        
        # Forward propagation (at this point, M_base is treated as a fixed function, and the gradient is only passed back to v_context -> FutureStream)
        # Use _process_one_batch to ensure that the normalization logic of the mainFFN is applied
        outputs_proactive = self._process_one_batch(
            dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode, context=v_context
        )
        y_hat_proactive_with_grad = outputs_proactive['pred']

        for p, rg in zip(self.m_base_model.parameters(), base_requires_grad):
            p.requires_grad = rg

        # --- 3.  (Gating & Fusion) ---
        y_hat_base_detached = y_hat_base.detach()
        y_hat_proactive_detached = y_hat_proactive_with_grad.detach()
    
        if self.gating_net is not None:
            gating_out = self.gating_net(y_hat_base_detached, y_hat_proactive_detached)
            a_vector = gating_out['a_vector'].unsqueeze(1) # [B, 1, D]
            y_hat_final = (1 - a_vector) * y_hat_base + a_vector * y_hat_proactive_detached

            # Ablation Experiment 2  ---- w/o future
            # y_hat_final = y_hat_base
            # Ablation Experiment 2  ---- w/o future
        else:
            y_hat_final = 0.5 * y_hat_base + 0.5 * y_hat_proactive_detached

        # Ablation Experiment 3  ---- w/o gating
        # y_hat_final = 0.5 * y_hat_base + 0.5 * y_hat_proactive_detached
        # Ablation Experiment 3  ---- w/o gating
        return {
            'pred_base': y_hat_base,                 
            'pred_proactive_grad': y_hat_proactive_with_grad, 
            'pred_proactive_val': y_hat_proactive_detached,   
            'pred_final': y_hat_final,              
        }

    def train_step(
        self,
        train_data: DatasetCustom,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
        batch_x_mark: torch.Tensor,
        batch_y_mark: torch.Tensor
    ) -> Dict[str, float]:
        """
            Offline training steps
        """
        self.opt['train'][0].zero_grad() # M_base opt
        self.opt['train'][1].zero_grad() # FutureStream opt

        outputs = self._run_prediction_phase(train_data, batch_x, batch_y, batch_x_mark, batch_y_mark, mode='train')
              
        if self.args.y_model_main=='FITS':
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            lalala = {
                'true': batch_y.to(self.device).float(),
                'batch_xy': torch.cat([batch_x, batch_y], dim=1).float()
            }
            true_y = self.mainFFN.gt4update(lalala)
        else:
            true_y = self.mainFFN.gt4update({'true': batch_y.to(self.device).float()})

        # 1. Loss Base -> M_base
        loss_base = self.criterion(outputs['pred_base'], true_y)
        loss_base.backward() 
        
        # 2. Loss Proactive -> FutureStream
        loss_proactive = self.criterion(outputs['pred_proactive_grad'], true_y)
        loss_proactive.backward() 
        
        self.opt['train'][0].step() 
        self.opt['train'][1].step() 

        return {'loss': loss_base.item() + loss_proactive.item()}

    def test_step(self, dataset_object, current_data, past_data=None, prev_outputs=None, mode = 'test') -> Dict:
        # --- 1. Update stage ---
        self._run_online_update_phase(past_data, prev_outputs, current_data, dataset_object)

        # --- 2. Prediction stage ---
        batch_x, batch_y, batch_x_mark, batch_y_mark = current_data
        with torch.no_grad():
            outputs = self._run_prediction_phase(dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode='test')
        
        final_outputs = {
            'pred': outputs['pred_final'], 
            'true': batch_y,
            'pred_base': outputs['pred_base'],
            'pred_proactive': outputs['pred_proactive_val']
        }
        return self.clean(final_outputs)
    @torch.no_grad()
    def valid_step(
        self,
        valid_data: DatasetCustom,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
        batch_x_mark: torch.Tensor,
        batch_y_mark: torch.Tensor
    ) -> Dict[str, float]:
        """
            Verification steps 
        """
        outputs = self._run_prediction_phase(
            valid_data, batch_x, batch_y, batch_x_mark, batch_y_mark, mode='valid'
        )

        if self.args.y_model_main == 'FITS':
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            lalala = {
                'true': batch_y.float(),
                'batch_xy': torch.cat([batch_x, batch_y], dim=1).float()
            }
            true_y = self.mainFFN.gt4update(lalala)
        else:
            true_y = self.mainFFN.gt4update({'true': batch_y.to(self.device).float()})

        loss_base = self.criterion(outputs['pred_base'], true_y)
        loss_proactive = self.criterion(outputs['pred_proactive_grad'], true_y)

        return {
            'loss': (loss_base.item() + loss_proactive.item()),
        }

    def _run_online_update_phase(self, past_data, prev_outputs, current_data, dataset_object):
    
        if past_data is not None:
            past_x, past_y, _, _ = past_data
            past_x = past_x.to(self.device)
    
            with torch.no_grad():
                p_new_past = self._get_pattern_vector(
                    past_x, past_y.to(self.device)
                )
                _, p_match_indices, _ = self._find_closest_prototype(p_new_past)
    
            self.buffer.add(past_data, p_match_indices.item())
    
            # a. History Update
            self._wisdom_replay_update()
    
            # b. Future Update
            self._future_update(past_data, dataset_object)
    
        if prev_outputs is not None:
            # c. Present Update
            self._present_update(prev_outputs, current_data)

    def _future_update(self, past_data: tuple, dataset_object: DatasetCustom = None):
        """
            Only update the parameters of the FutureStream model
        """
        pass 
        
        past_x, past_y, past_x_mark, past_y_mark = past_data 
        
        if not isinstance(past_x, torch.Tensor):
            past_x = torch.tensor(past_x, dtype=torch.float32, device=self.device)
            past_y = torch.tensor(past_y, dtype=torch.float32, device=self.device)
            if past_x_mark is not None: past_x_mark = torch.tensor(past_x_mark, dtype=torch.float32, device=self.device) 
            if past_y_mark is not None: past_y_mark = torch.tensor(past_y_mark, dtype=torch.float32, device=self.device)
        else:
            past_x = past_x.to(self.device).float()
            past_y = past_y.to(self.device).float()

        if self.args.y_model_main=='FITS':
            lalala = {
                'true': past_y.to(self.device).float(),
                'batch_xy': torch.cat([past_x, past_y], dim=1).float()
            }
            true_y = self.mainFFN.gt4update(lalala)
        else:
            true_y = self.mainFFN.gt4update({'true': past_y})

        self.opt['online_future'][0].zero_grad()

        base_requires_grad = [p.requires_grad for p in self.m_base_model.parameters()]
        for p in self.m_base_model.parameters():
            p.requires_grad = False

        with torch.enable_grad():
            # 1. Future Model Forward
            v_context = self.future_stream_model(past_x)['v_context']
            
            # 2. Base Model Forward (Frozen) with Context
            if dataset_object is not None:
                out = self.mainFFN.ffn(dataset_object, past_x, past_y, past_x_mark, past_y_mark, mode='train', context=v_context)
                y_hat_proactive = out['pred']
            else:
                y_hat_proactive = self.m_base_model(past_x, context=v_context)['pred']

            loss_proactive = self.criterion(y_hat_proactive, true_y)
            loss_proactive.backward()
            self.opt['online_future'][0].step()

        for p, rg in zip(self.m_base_model.parameters(), base_requires_grad):
            p.requires_grad = rg

    def _present_update(self, prev_outputs: dict, current_data: tuple):
        """
            Update the GatingNet based on the prediction of t-1 and the actual value of t.
        """
        y_hat_base_prev = prev_outputs['pred_base']       # [B, L, D]
        y_hat_proactive_prev = prev_outputs['pred_proactive'] # [B, L, D]
        
        current_x, _, _, _ = current_data
        current_x = current_x.to(self.device).float()
        
        if not isinstance(y_hat_base_prev, torch.Tensor):
            y_hat_base_prev = torch.tensor(y_hat_base_prev, dtype=torch.float32, device=self.device)
            y_hat_proactive_prev = torch.tensor(y_hat_proactive_prev, dtype=torch.float32, device=self.device)

        pred_base_t = y_hat_base_prev[:, 0, :]      
        pred_proactive_t = y_hat_proactive_prev[:, 0, :] 
        
        true_y_t = current_x[:, -1, :]
        
        error_base_t = (pred_base_t - true_y_t)**2
        error_proactive_t = (pred_proactive_t - true_y_t)**2

        with torch.no_grad():
            target_a = (error_base_t / (error_proactive_t + error_base_t + 1e-6)).float() 

        self.opt['online_present'][0].zero_grad()
        
        a_vector = self.gating_net(y_hat_base_prev.detach(), y_hat_proactive_prev.detach())['a_vector'] 

        if a_vector.shape[1] != target_a.shape[1]:
             target_a = target_a.expand_as(a_vector)
             
        loss_gating = self.criterion(a_vector, target_a)
        
        loss_gating.backward()
        self.opt['online_present'][0].step()
