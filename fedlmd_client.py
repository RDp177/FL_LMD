"""Persistent FL-LMD client: local supervised training, prediction on the proxy pool
and distillation toward the consensus."""

import torch

import config
from model   import build_model, forward
from trainer import local_train, local_evaluate, predict_on_proxy, distill_train


class FedDFClient:
    def __init__(self, client_info: dict, device: torch.device):
        self.info  = client_info
        self.cid   = client_info["cid"]
        self.device = device

        self.architecture = client_info["architecture"]
        self.encoder       = client_info["encoder"]
        self.model = build_model(self.architecture, self.encoder).to(device)

        self.train_loader = None
        self.val_loader   = None
        self.test_loader  = None
        self.proxy_loader = None
        self.proxy_train_loader = None

        # Best own-val IoU so far and its round (drives per-client checkpointing).
        self.best_val_iou   = -1.0
        self.best_val_round = -1

    def local_supervised_train(self, stats: dict = None) -> tuple:
        return local_train(self.model, self.train_loader, self.device, stats=stats)

    def evaluate_own_val(self) -> tuple:
        return local_evaluate(self.model, self.val_loader, self.device)

    def predict_on_proxy(self, score: dict = None, domain_ids=None):
        return predict_on_proxy(self.model, self.proxy_loader, self.device,
                                score=score, domain_ids=domain_ids)

    def distill_from_consensus(self, consensus) -> float:
        # Clients always digest the consensus only (alpha stays 0).
        return distill_train(self.model, self.proxy_loader, consensus, self.device,
                             shuffled_loader=self.proxy_train_loader)

    def evaluate_on(self, loader, stats: dict = None) -> tuple:
        return local_evaluate(self.model, loader, self.device, stats=stats)

    def predict_probs_on(self, loader):
        """Same as predict_on_proxy, for any loader."""
        return predict_on_proxy(self.model, loader, self.device)
