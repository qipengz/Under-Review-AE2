import torch
import torch.nn as nn
import utils.regularizations
from torch.utils.data import DataLoader, Dataset
from utils.datasets import CustomDataset

class BasicTrainer(nn.Module):
    def __init__(self):
        super(BasicTrainer, self).__init__()
        self.train_loader = None
        self.test_loader = None

    def get_dataloader(self, X_train, y_train, X_test, y_test, batch_size, return_dataloader=False):
        self.train_loader = DataLoader(
            dataset=CustomDataset(X_train,y_train),
            batch_size=batch_size,
            shuffle=True
        )
        self.test_loader = DataLoader(
            dataset=CustomDataset(X_test,y_test),
            batch_size=batch_size,
            shuffle=False
        )
    
    def train(self, model, lr, epochs, step_size=3, gamma=0.5):
        self.lr = lr
        self.optim = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optim, step_size=10, gamma=0.5)
        self.training_loop(model, epochs)

    def training_loop(self, model, epochs):
        pass

class GeodesicAutoencoderTrainer(BasicTrainer):
    def __init__(self, regularization, GeoD, lam=1):
        super(GeodesicAutoencoderTrainer, self).__init__()
        self.GeoD = GeoD # geodesic distance matrix
        self.lam = lam # regularization coefficient
        if regularization == 'GeoLoss':
            self.reg = utils.regularizations.GeoLoss(GeoD)
        elif regularization == 'LipLoss':
            self.reg = utils.regularizations.LipLoss(GeoD)
        elif regularization == 'SPAELoss':
            self.reg = utils.regularizations.SPAELoss(GeoD)
        else:
            raise ValueError("Invalid regularization type")

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        for epoch in range(epochs): 
            for x, _, ids in self.train_loader:
                model.train()
                model.zero_grad()

                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)

                self.reg.change_D(self.GeoD[ids,:][:,ids])
                regularization_loss = self.reg(z_hat)
                train_total_loss = criterion(x_hat, x) + self.lam * regularization_loss
                train_total_loss.backward()
                self.optim.step()

            model.encoder.eval()
            model.decoder.eval()
            for x, _, ids in self.test_loader:
                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                test_recon_loss = criterion(x_hat, x)

            print("Epoch: [{}/{}], \tTrain Reconstruction Loss: {}\t Regularization: {}\n"\
                  "\t\tTest Reconstruction Loss: {}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                regularization_loss.data.item(),
                test_recon_loss.data.item()
            ))

