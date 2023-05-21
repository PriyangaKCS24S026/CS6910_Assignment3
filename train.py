PATH_TO_DATA = "/home/a01hw1906684/Downloads/CS6910/Assignment3/aksharantar_sampled/tam/"


import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
import wandb
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import seaborn as sns
import random


torch.manual_seed(22)


device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")

eng_alphabets = 'abcdefghijklmnopqrstuvwxyz'
pad_char = '-PAD-'

eng_alpha2index = {pad_char: 0}
for index, alpha in enumerate(eng_alphabets):
    eng_alpha2index[alpha] = index+1

tamil_alphabets = [chr(alpha) for alpha in range(2944, 3072)]
tamil_char_size = len(tamil_alphabets)

tamil_alpha2index = {pad_char: 0}
for index, alpha in enumerate(tamil_alphabets):
    tamil_alpha2index[alpha] = index+1

max_eng_len=0
max_tamil_len=0
class DataLoader(Dataset):
    def __init__(self, filename):
        self.eng_words, self.tamil_words,self.max_eng,self.max_tamil = self.read_data(filename)
        max_eng_len=self.max_eng
        max_tamil_len=self.max_tamil
        self.shuffle_indices = list(range(len(self.eng_words)))
        random.shuffle(self.shuffle_indices)
        self.shuffle_start_index = 0
        
    def __len__(self):
        return len(self.eng_words)
    
    def __getitem__(self, idx):
        return self.eng_words[idx], self.tamil_words[idx]

    def read_data(self,filepath):
        f = open(filepath)
        X = []
        y = []
        in_vocab=set()
        out_vocab=set()
        for line in f:
            fields=line.split(',')
            in_word=fields[0]
            out_word=fields[1][0:-1]
            # for word in in_word:
            X.append(in_word)
            #for word in out_word:
            y.append(out_word)
        f.close()
        #print("Length of X: ",len(X))
        #print("Length of y: ",len(y))
        # print("Example words: ")
        # for i in range(0,10):
        #   print(X[i]+" - "+y[i])
        return X,y,len(max(X,key=len)),len(max(y,key=len))
    
    def get_batch_from_array(self, batch_size, array):
        end = self.shuffle_start_index + batch_size # what index till i want to go.
        batch = []
        if end >= len(self.eng_words): # if we overflow the words array , we have to loop back.
            batch = [array[i] for i in self.shuffle_indices[0:end%len(self.eng_words)]]
            end = len(self.eng_words)
        return batch + [array[i] for i in self.shuffle_indices[self.shuffle_start_index : end]]
    
    def get_batch(self, batch_size, postprocess = True):
        eng_batch = self.get_batch_from_array(batch_size, self.eng_words)
        tamil_batch = self.get_batch_from_array(batch_size, self.tamil_words)
        self.shuffle_start_index += batch_size + 1
        if self.shuffle_start_index >= len(self.eng_words):
            random.shuffle(self.shuffle_indices)
            self.shuffle_start_index = 0
            
        return eng_batch, tamil_batch

train_data = DataLoader(PATH_TO_DATA+'tam_train.csv')
valid_data = DataLoader(PATH_TO_DATA+'tam_valid.csv')
test_data  = DataLoader(PATH_TO_DATA+'tam_test.csv')

print("Train Set Size:\t", len(train_data))
print("Test Set Size:\t", len(test_data))


def word_rep(word, letter2index, device = 'cpu'):
    rep = torch.zeros(len(word)+1, 1, len(letter2index)).to(device)
    for letter_index, letter in enumerate(word):
        pos = letter2index[letter]
        rep[letter_index][0][pos] = 1
    pad_pos = letter2index[pad_char]
    rep[letter_index+1][0][pad_pos] = 1
    return rep

def word_eng_rep(word, letter2index, device = 'cpu'):
    gt_rep = torch.zeros([30, 1], dtype=torch.long).to(device)
    for letter_index, letter in enumerate(word):
        #print("Letter: ",letter)
        pos = letter2index[letter]
        gt_rep[letter_index][0] = pos
    for i in range(letter_index+1,30):
      gt_rep[i][0] = letter2index[pad_char]
    return gt_rep

def gt_rep(word, letter2index, device = 'cpu'):
    gt_rep = torch.zeros([len(word)+1, 1], dtype=torch.long).to(device)
    for letter_index, letter in enumerate(word):
        #print("Letter: ",letter)
        pos = letter2index[letter]
        gt_rep[letter_index][0] = pos
    gt_rep[letter_index+1][0] = letter2index[pad_char]
    return gt_rep


MAX_OP_CHAR = 30
class Transliteration_Seq2Seq(nn.Module):
    
    def __init__(self, input_size, hidden_size, output_size,num_enc_layers,num_dec_layers,drop_rate,cell_type,verbose=False):
        super(Transliteration_Seq2Seq, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_enc_layers=num_enc_layers
        self.num_dec_layers=num_dec_layers
       
        if cell_type=="rnn":
            #self.embedding = nn.Embedding(num_embeddings=27,embedding_dim=embedding_dim)
            self.encoder_layer = nn.RNN(input_size, hidden_size,num_layers=num_enc_layers,dropout=drop_rate)
            #self.embedding2 = nn.Embedding(num_embeddings=128,embedding_dim=embedding_dim)
            self.decoder_layer = nn.RNN(output_size,hidden_size,num_layers=num_dec_layers,dropout=drop_rate)
        elif cell_type=="gru":
            #self.embedding = nn.Embedding(num_embeddings=27,embedding_dim=embedding_dim)
            self.encoder_layer = nn.GRU(input_size, hidden_size,num_layers=num_enc_layers,dropout=drop_rate)
            #self.embedding2 = nn.Embedding(num_embeddings=128,embedding_dim=embedding_dim)
            self.decoder_layer = nn.GRU(output_size,hidden_size,num_layers=num_dec_layers,dropout=drop_rate)
        else:
            #self.embedding = nn.Embedding(num_embeddings=27,embedding_dim=embedding_dim)
            self.encoder_layer = nn.LSTM(input_size, hidden_size,num_layers=num_enc_layers,dropout=drop_rate)
            #self.embedding2 = nn.Embedding(num_embeddings=128,embedding_dim=embedding_dim)
            self.decoder_layer = nn.LSTM(output_size,hidden_size,num_layers=num_dec_layers,dropout=drop_rate)

        self.lin = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=2)
        
        self.verbose = verbose
        
    def forward(self, input, max_output_chars = MAX_OP_CHAR, device = 'cpu', ground_truth = None):
        
        # encoder
        # input=input.view(1,1,-1)
        # print(input.int())
        # for i,c in enumerate(input):
        #   ip=c
          #print(ip.shape)
          #ip=ip.view(1,1,-1)
          #print("Input shape: ",ip.shape)
          #embedded=self.embedding(ip.int())
          #output=embedded.view(len(ip),1, -1)
          #print(embedded.shape)
          # output=embedded.view(len(input),1, -1)
        out, hidden = self.encoder_layer(input)
          
        #print('Encoder input', input.shape)
        #print('Encoder output', out.shape)
        #print('Encoder hidden', hidden[0].shape)
        
        # decoder
        #decoder_state = hidden[1,:,:].reshape(1,1,self.hidden_size)
        decoder_state = hidden
        decoder_input = torch.zeros(self.num_dec_layers, 1, self.output_size).to(device) # also can be variable i.e learned from data.
        outputs = []     
        for i in range(max_output_chars):
            
            out, decoder_state = self.decoder_layer(decoder_input, decoder_state)
            #if self.verbose:
             #   print('Decoder intermediate output', out.shape)
            
            out = self.lin(decoder_state[0])
            #print("Out shape: ",out.shape)
            if len(out.shape)==3:
                out = out[1,:,:].reshape(1,1,self.output_size)
            else:
                out = out[:,:].reshape(1,1,self.output_size)
            out = self.softmax(out)
            outputs.append(out.view(1, -1))
            max_idx = torch.argmax(out, 2, keepdim=True)
            
            if not ground_truth is None:
                max_idx = ground_truth[i].reshape(1, 1, 1)
            ohe = torch.FloatTensor(out.shape).to(device)
            ohe.zero_()
            ohe.scatter_(2, max_idx, 1)
            decoder_input = ohe.detach() 
            
        return outputs


def infer(model, eng_word,shape,device ='cpu'):
    input_ = word_rep(eng_word,eng_alpha2index,device)
    outputs = model(input_,shape,device) 
    return outputs

def train_batch(model, opt, criterion, batch_size, device = 'cpu', teacher_force = False):
    
    model.train().to(device)
    opt.zero_grad()
    eng_batch, tamil_batch = train_data.get_batch(batch_size)
    
    total_loss = 0
    for i in range(batch_size):
        
        input = word_rep(eng_batch[i], eng_alpha2index, device)
        #print(input.shape)
        gt = gt_rep(tamil_batch[i], tamil_alpha2index, device)
        outputs = model(input, gt.shape[0], device, ground_truth = gt if teacher_force else None)
        
        for index, output in enumerate(outputs):
            loss = criterion(output, gt[index]) / batch_size
            loss.backward(retain_graph = True)
            total_loss += loss
        
    opt.step()
    return total_loss/batch_size

def begin_train(model, lr = 0.01, epoch = 5, batch_size = 10, momentum = 0.9, teacher_forcing_prob=0.5,name='common',display_freq=5, device = 'cpu'):
    
    model = model.to(device)
    criterion = nn.NLLLoss(ignore_index = -1)
    opt = optim.Adam(model.parameters(), lr=lr)
    teacher_force_upto = epoch*teacher_forcing_prob
    loss_arr = np.zeros(epoch + 1)
    loss_value=float('inf')
    for i in range(epoch):
        loss_arr[i+1] = (loss_arr[i]*i + train_batch(model, opt, criterion, batch_size, device = device, teacher_force=i<teacher_force_upto))/(i+1)
        print('Iteration', i, 'Loss', loss_arr[i])
        accuracy = calc_accuracy(model,valid_data) * 100
        print('Accuracy w/o attention '+str(accuracy)+' Epoch '+str(i))
        wandb.log({'Epoch':i,'train_loss':loss_arr[i],'validation_accuracy':accuracy})
        if loss_value>loss_arr[i]:
            torch.save(model, name+'model.pt')
            loss_value=loss_arr[i]
    return loss_arr


def calc_accuracy(model, data,device = 'cpu'):
    model = model.eval().to(device)
    predictions = []
    accuracy = 0
    for i in range(len(data)):
        eng, tamil = data[i]
        gt = gt_rep(tamil, tamil_alpha2index, device)
        outputs = infer(model, eng, gt.shape[0], device)
        correct = 0
        for index, out in enumerate(outputs):
            val, indices = out.topk(1)
            tamil_pos = indices.tolist()[0]
            if tamil_pos[0] == gt[index][0]:
                correct += 1
        accuracy += correct/gt.shape[0]
    accuracy /= len(data)
    return accuracy


sweep_config1 = {
        "name" : "Random Sweep",
        "method" : "random",
        "metric" : {
            "name" : "validation_accuracy",
            "goal" : "maximize"
        },
        "parameters":{
            "max_epochs":{
                "values" : [30]
            },
            "num_encoder_layers":{
                "values" : [2,3]
            },
            "num_hidden_neurons":{
                "values" : [16,32,64,256]
            },
            "cell_type" : {
                "values" : ["rnn","lstm","gru"]
            },
            "bidirectional":{
                "values" : [False]
            },
            "dropout" :{
                "values" : [0.0,0.2,0.3]
            },
            "teacher_forcing_prob":{
                "values" : [0.5]
            },
            "optimizer" : {
                "values" : ["ADAM"]
            },
            "learning_rate":{
                "values" : [0.001]
            }
        }
    }
sweep_config2 = {
        "name" : "Random Sweep",
        "method" : "random",
        "metric" : {
            "name" : "validation_accuracy",
            "goal" : "maximize"
        },
        "parameters":{
            "max_epochs":{
                "values" : [20]
            },
            "num_encoder_layers":{
                "values" : [2,3]
            },
            "num_hidden_neurons":{
                "values" : [32,64,256]
            },
            "cell_type" : {
                "values" : ["rnn","lstm","gru"]
            },
            "bidirectional":{
                "values" : [False]
            },
            "dropout" :{
                "values" : [0.0,0.2,0.3]
            },
            "teacher_forcing_prob":{
                "values" : [0.5]
            },
            "optimizer" : {
                "values" : ["ADAM"]
            },
            "learning_rate":{
                "values" : [0.001]
            }
        }
    }

sweep_config3 = {
        "name" : "Bayes Sweep",
        "method" : "bayes",
        "metric" : {
            "name" : "validation_accuracy",
            "goal" : "maximize"
        },
        "parameters":{
            "max_epochs":{
                "values" : [30]
            },
            "num_encoder_layers":{
                "values" : [2,3]
            },
            "num_hidden_neurons":{
                "values" : [64,256]
            },
            "cell_type" : {
                "values" : ["rnn","lstm","gru"]
            },
            "bidirectional":{
                "values" : [False]
            },
            "dropout" :{
                "values" : [0.0,0.2]
            },
            "teacher_forcing_prob":{
                "values" : [0.5]
            },
            "optimizer" : {
                "values" : ["ADAM"]
            },
            "learning_rate":{
                "values" : [0.001]
            }
        }
    }
sweep_id = wandb.sweep(sweep_config3,project='CS6910_Assignment_3')

def start_sweep():
    wandb.init(resume=True)
    wandb.run.name = "el_" + str(wandb.config.num_encoder_layers) + "_dl_" + str(wandb.config.num_encoder_layers) + "_hn_" + str(wandb.config.num_hidden_neurons) + "_opt_" + str(wandb.config.optimizer) + "_lr_" + str(wandb.config.learning_rate) + "_type_"+str(wandb.config.cell_type) + "_drop_" + str(wandb.config.dropout) + "_tfp_"+ str(wandb.config.teacher_forcing_prob)+ "_epoch_" + str(wandb.config.max_epochs) + "_bd_" + str(wandb.config.bidirectional)
    CONFIG = wandb.config
    model = Transliteration_Seq2Seq(len(eng_alpha2index),wandb.config.num_hidden_neurons, len(tamil_alpha2index),wandb.config.num_encoder_layers,wandb.config.num_encoder_layers,wandb.config.dropout,wandb.config.cell_type)
    begin_train(model, lr=wandb.config.learning_rate, epoch=wandb.config.max_epochs, batch_size = 100, display_freq=1, teacher_forcing_prob=wandb.config.teacher_forcing_prob,name=wandb.run.name,device = device_gpu)

wandb.agent(sweep_id,start_sweep,count=40)
wandb.finish()

net = Transliteration_Seq2Seq(len(eng_alpha2index),256, len(tamil_alpha2index),2,2,0.2,"lstm")
begin_train(net, lr=0.001, epoch=30, batch_size = 100, display_freq=1, teacher_forcing_prob=0.5,name="prediction_run",device = device_gpu)
