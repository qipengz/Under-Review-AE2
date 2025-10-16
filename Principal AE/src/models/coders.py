import torch.nn as nn
import torch
#create the encoder and decoder

class Encoder(nn.Module):
    def __init__(self, input_size=3, hidden_layer_size=512, latent_size=2, dropout_prob=None):
        super(Encoder, self).__init__()
        #if dropout_prob is real number
        self.latent_size = latent_size
        self.component = 1 # component keeped
        if dropout_prob == None:
            self.dropout_p = None
        elif isinstance(dropout_prob, (int, float)):
            self.dropout_p = [dropout_prob] * (latent_size-1)
        elif isinstance(dropout_prob, list) and len(dropout_prob) == latent_size - 1 and all(isinstance(p, (int, float)) for p in dropout_prob):
            self.dropout_p = dropout_prob
        else:
            raise ValueError("dropout_prob must be a real number or a list of length {} with real numbers".format(latent_size-1))
        self.hidden = nn.Sequential(
            nn.Linear(input_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            # nn.Linear(hidden_layer_size, hidden_layer_size),
            # nn.ELU(),
            #nn.Linear(hidden_layer_size, latent_size),
        )
        self.layer_out = nn.Linear(hidden_layer_size, self.latent_size)

    # def forward(self, x):
    #     x = self.hidden(x)
    #     z = self.layer_out(x)
    #     if self.dropout_p == None:
    #         return z
    #     if self.training:
    #         drop = torch.tensor([True]*z.size(0))
    #         for i in range(self.latent_size-1): 
    #             mask = torch.rand(z.size(0))  < self.dropout_p[i]
    #             drop = drop & mask
    #             #Drop the ith component
    #             z[:, self.latent_size-i-1] = z[:, self.latent_size-i-1] * (~drop).float()
    #     return z

    def forward(self, x):
        self.component = 1
        x = self.hidden(x)
        z = self.layer_out(x)
        if self.dropout_p == None:
            return z
        if self.training:
            for i in range(self.latent_size-1): 
                if torch.rand(1).item() < self.dropout_p[i]:
                    z[:, self.latent_size-i-1] = 0
                else:
                    self.component = self.latent_size-i
                    break 
        return z

    def change_dropout(self, idx, p):
        self.dropout_p[idx] = p
    
    def encode_full(self, x):
        x = self.hidden(x)
        z = self.layer_out(x)
        return z
    
    
    # def forward(self, x):
    #     x = self.hidden(x)
    #     x1 = self.layer11(x)
    #     #x2 = self.layer12(x)
    #     if self.training:
    #         if torch.rand(1).item() < self.dropout_pp:
    #             x3 = torch.zeros_like(x1) # Dropout x3
    #             if torch.rand(1).item() < self.dropout_pp:
    #                 #x2 = torch.zeros_like(x1)
    #                 x2 = self.layer12(x)
    #             else:
    #                 x2 = self.layer12(x)
    #         else:
    #             x2 = self.layer12(x)
    #             x3 = self.layer13(x)
    #     else:
    #         #x3 = torch.zeros_like(x1)
    #         x2 = self.layer12(x)
    #         x3 = self.layer13(x)
    #     x = torch.cat((x1, x2, x3), 1)
    #     return x

class Decoder(nn.Module):
    def __init__(self, latent_size=2, hidden_layer_size=512, output_size=3):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            # nn.Linear(hidden_layer_size, hidden_layer_size),
            # nn.ELU(),

            nn.Linear(hidden_layer_size, output_size),
        )

    def forward(self, x):
        x = self.decoder(x)
        return x

