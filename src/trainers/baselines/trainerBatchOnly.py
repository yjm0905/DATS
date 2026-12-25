import torch
from typing import Dict

from trainers.trainerBatch import TrainerBatch 

class Trainer(TrainerBatch):
    """
        (Batch Learning Baseline).
    """
    def __init__(self, args, main_model, gating_model=None, future_model=None):

        super().__init__(args, main_model)
    
        self.m_base_model = self.main_model
        
        assert gating_model is None, "BatchOnly trainer does not use GatingNet."
        assert future_model is None, "BatchOnly trainer does not use FutureStream."

    def _process_one_batch(self, dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode='train') -> Dict:
        """
            Perform a simple forward propagation only through the M_base model.
        """

        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)

        outputs = self.mainFFN.ffn(dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode)
        
        return outputs

    def test_step(self, dataset_object, current_data, past_data=None, prev_outputs=None) -> Dict:

        batch_x, batch_y,batch_x_mark, batch_y_mark = current_data
        
        with torch.no_grad():
            outputs = self._process_one_batch(dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark, mode='test')

        pred = outputs['pred'].detach().cpu()
        true = batch_y.detach().cpu()

        del outputs
        torch.cuda.empty_cache()

        return {'pred': pred, 'true': true}
        