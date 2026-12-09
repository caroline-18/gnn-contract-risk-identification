"""Train a CPU demo checkpoint using the original project modules."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch_geometric.loader import DataLoader

from data_processing import process_contract_pdf
from graph_construction import generate_node_embeddings, build_graph, convert_nx_to_pyg_data
from model_definition import GATModel
from train import create_labels

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 201:
        raise ValueError('epochs must be between 1 and 201')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    paths = sorted((ROOT / 'data' / 'contracts').rglob('*.pdf'))
    if len(paths) < 5:
        raise RuntimeError('Not enough contracts for a train/test split.')
    random.shuffle(paths)
    split = int(len(paths) * .8)
    skipped = []

    def graphs(paths):
        output = []
        for path in paths:
            nodes = process_contract_pdf(str(path))
            if not nodes:
                skipped.append(str(path.relative_to(ROOT)))
                continue
            labels, _ = create_labels(nodes)
            graph = build_graph(generate_node_embeddings(nodes))
            output.append(convert_nx_to_pyg_data(graph, labels))
        if not output:
            raise RuntimeError('No readable contract graphs in split.')
        return output

    train_graphs = graphs(paths[:split])
    test_graphs = graphs(paths[split:])
    train_loader = DataLoader(train_graphs, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=4, shuffle=False)
    labels = torch.cat([g.y for g in train_graphs])
    counts = torch.bincount(labels, minlength=3)
    if (counts == 0).any():
        raise RuntimeError('Training split is missing a risk class.')
    weights = labels.numel() / (3 * (counts.float() + 1))
    model = GATModel(384, 64, 3, heads=4).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=.005, weight_decay=5e-4)
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total_loss, total_weight = 0.0, 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = F.nll_loss(model(batch), batch.y, weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss.')
            loss.backward()
            optimizer.step()
            w = weights[batch.y].sum().item()
            total_loss += loss.item() * w
            total_weight += w
        losses.append(total_loss / total_weight)
        print(f'Epoch {epoch+1}/{args.epochs}: {losses[-1]:.4f}', flush=True)
    model.eval()
    truth, predictions = [], []
    with torch.inference_mode():
        for batch in test_loader:
            truth.extend(batch.y.tolist())
            predictions.extend(model(batch).argmax(dim=1).tolist())
    metrics = {
        'epochs': args.epochs,
        'train_contracts': len(train_graphs),
        'test_contracts': len(test_graphs),
        'skipped_empty_contracts': len(skipped),
        'train_class_counts': counts.tolist(),
        'losses': losses,
        'report': classification_report(truth, predictions, labels=[0,1,2],
            target_names=['Low','Medium','High'], output_dict=True, zero_division=0),
        'accuracy': float(np.mean(np.asarray(truth) == np.asarray(predictions))),
        'confusion_matrix': confusion_matrix(truth, predictions, labels=[0,1,2]).tolist(),
        'label_source': 'Keyword lexicon (weak supervision)',
        'batch_size': 4,
    }
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out / 'demo_model.pt')
    (out / 'demo_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print('Demo checkpoint and evaluation saved.')


if __name__ == '__main__':
    main()
