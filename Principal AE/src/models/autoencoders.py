from . import coders
import torch.nn as nn
import torch

class Autoencoder(nn.Module):
    def __init__(self, input_size=3, hidden_layer_size=512, latent_size=2, dropout_prob=0.1):
        super(Autoencoder, self).__init__()
        self.encoder = coders.Encoder(input_size=input_size, hidden_layer_size=hidden_layer_size, latent_size=latent_size, dropout_prob=dropout_prob)
        self.decoder = coders.Decoder(latent_size=latent_size, hidden_layer_size=hidden_layer_size, output_size=input_size)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon
    
    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))

    def get_encoder_jacobian(self, x):
        jacobian = torch.autograd.functional.jacobian(self.encoder, x, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)
    
    def get_decoder_jacobian(self, z):
        jacobian = torch.autograd.functional.jacobian(self.decoder, z, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)
