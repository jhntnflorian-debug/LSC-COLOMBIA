import os
import numpy as np

def load_sequence_data(datasets_dir, actions, sequence_length, no_sequences):
    """
    Carga los datos de keypoints guardados en el disco.
    """
    label_map = {label:num for num, label in enumerate(actions)}
    sequences, labels = [], []
    
    for action in actions:
        action_path = os.path.join(datasets_dir, action)
        if not os.path.exists(action_path):
            continue
            
        for sequence in range(no_sequences):
            window = []
            seq_path = os.path.join(action_path, str(sequence))
            if not os.path.exists(seq_path):
                continue
                
            for frame_num in range(sequence_length):
                res = np.load(os.path.join(seq_path, "{}.npy".format(frame_num)))
                window.append(res)
            
            sequences.append(window)
            labels.append(label_map[action])
            
    return np.array(sequences), np.array(labels)
