import torch
import numpy as np
from collections import deque 

class PrototypeReplayBuffer:
    """
        An advanced first-in-first-out heavy buffer zone designed for the prototype guiding framework.
        It stores pairs of (X, Y,...) data and records to which prototype each data pair belongs.
        When the buffer is full, the oldest data is automatically discarded (FIFO).
    """
    def __init__(self, capacity: int):
        """
        Args:
            capacity (int): The maximum number of samples that the buffer can store.
        """
        # Use a double-ended queue with a maximum length limit.
        self.memory = deque(maxlen=capacity)

    def add(self, data_tuple: tuple, proto_index: int):
        """
            Add a new sample to the buffer along with its corresponding prototype index.
            If the queue is full, the oldest element will be automatically discarded.
        """
        self.memory.append((data_tuple, proto_index))

    def weighted_sample(self, batch_size: int, sampling_probs: torch.Tensor) -> tuple:
        """
            A completely robust weighted sampling function.
            Regardless of the buffer size, the validity of the weights, 
            and the existence of the proto, it always returns a valid batch.
        """

        buffer_size = len(self)
        if buffer_size == 0:
            return None, None  
        
        # ---- 1. sampling_probs  ----
        pvals = sampling_probs.detach().cpu().double().numpy()

        pvals = np.nan_to_num(pvals, nan=0.0, posinf=0.0, neginf=0.0)

        pvals = np.maximum(pvals, 0)

        total = pvals.sum()
        if total == 0:
            pvals = np.ones_like(pvals) / len(pvals)
        else:
            pvals = pvals / total

        pvals = pvals / pvals.sum()

        num_samples_per_proto = np.random.multinomial(batch_size, pvals)

        K = len(sampling_probs)  
        data_by_proto = [[] for _ in range(K)]

        for i, (_, proto_idx) in enumerate(self.memory):
            if 0 <= proto_idx < K:
                data_by_proto[proto_idx].append(i)

        final_indices = []

        for proto_k, num_to_sample in enumerate(num_samples_per_proto):
            if num_to_sample <= 0:
                continue

            if len(data_by_proto[proto_k]) > 0:
                sampled = np.random.choice(data_by_proto[proto_k], num_to_sample, replace=True)
                final_indices.extend(sampled.tolist())
            else:
                sampled = np.random.choice(buffer_size, num_to_sample, replace=True)
                final_indices.extend(sampled.tolist())

        if not final_indices:
            sampled = np.random.choice(buffer_size, batch_size, replace=True)
            final_indices = sampled.tolist()

        sampled_data = [self.memory[i][0] for i in final_indices]
        sampled_proto_indices = [self.memory[i][1] for i in final_indices]

        batch_tensors = tuple(
            torch.cat([item[i] for item in sampled_data], dim=0)
            for i in range(4)
        )

        return batch_tensors, torch.tensor(sampled_proto_indices, device=sampling_probs.device)


    def __len__(self):
        return len(self.memory)