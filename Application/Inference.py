import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from Model import KinkOscDetector
from Dataset import KinkOscDataset

def make_predictions(files_path, thres=0.5):
    
    dataset = KinkOscDataset(
        files_path,
        max_len=150,
        is_dir_path=True,
        is_augmented=False,
        two_channels=False,
        enhance=True
    )
    
    data_loader = DataLoader(dataset, batch_size=4)

    script_path = os.path.realpath(os.path.dirname(__file__))
    model = KinkOscDetector.load_from_checkpoint(
        os.path.join(script_path, "weights/weights.ckpt")
    )

    trainer = pl.Trainer(logger=False, enable_checkpointing=False)
    predictions = trainer.predict(model, dataloaders=data_loader)

    all_probs = []
    for batch in predictions:
        probs = batch["prob"] if isinstance(batch, dict) else batch
        all_probs.append(probs.detach().cpu())

    probs = torch.cat(all_probs).squeeze()[:, 1].numpy()

    # Absolute paths
    abs_files = [os.path.abspath(p) for p in dataset.labels]

    df = pd.DataFrame({'Files': [os.path.basename(p) for p in abs_files],
                       'proba': probs,
                       'path': abs_files})
    df['Kink oscillation'] = (df['proba'] >= thres).map({True: 'Yes', False: 'No'})
    return df