# --- cell 1 ---
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a PyTorch model and return training history.
    
    This is the standard PyTorch training pattern you'll use everywhere.
    Now you can use torch.optim to handle the gradient updates!
    
    Args:
        model: nn.Module to train
        X_train: training features, shape (N, ...)
        y_train: training labels, shape (N,)
        X_val: validation features, shape (M, ...)
        y_val: validation labels, shape (M,)
        epochs: number of training epochs
        batch_size: mini-batch size
        lr: learning rate
    
    Returns:
        history: List of dicts, one per epoch, with keys:
            - 'epoch': epoch number (starting from 1)
            - 'train_loss': average training loss for the epoch
            - 'val_loss': validation loss after the epoch
            - 'val_accuracy': validation accuracy after the epoch
    
    Steps:
        1. Create optimizer: optim.Adam(model.parameters(), lr=lr)
        2. Create loss function: nn.CrossEntropyLoss()
        3. For each epoch:
            a. Shuffle training data
            b. Loop over mini-batches:
                - optimizer.zero_grad()
                - Forward pass
                - Compute loss
                - loss.backward()
                - optimizer.step()
            c. Compute validation accuracy
            d. Append metrics to history
        4. Return history
    
    Hints:
        - torch.randperm(n) gives a random permutation for shuffling
        - Use model.train() before training, model.eval() before validation
        - Use torch.no_grad() during validation
        - logits.argmax(dim=1) gives predicted classes
    """
    # TODO: Implement the training loop
    N = X_train.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    
    history = []
    
    def one_train_step(model, x_batch, y_batch, opt):
        
        # zero grad
        opt.zero_grad()
        
        # forward pass
        pred = model(x_batch)
        
        # loss
        loss = F.cross_entropy(pred, y_batch)
        
        loss.backward()
        
        opt.step()
        
        return loss.item()
        
         
    
    
    for ep in range(epochs):
        ind = torch.randperm(N)
        train_loss = 0
        N_batch = 0
        model.train()
        for i in range(0, N, batch_size):
            train_loss += one_train_step(model, X_train[ind[i:i+batch_size], ...], y_train[ind[i:i+batch_size]], opt)
            N_batch += 1
        
        
        model.eval()
        
        with torch.no_grad():
            pred_val = model(X_val)
        
            val_loss = F.cross_entropy(pred_val, y_val)
            
            predictions = pred_val.argmax(dim=1)  # Get predicted class
            correct = (predictions == y_val).sum().item()
            val_accuracy = correct / len(y_val)
        
        
        
        history.append({'epoch': ep+1, 'train_loss': train_loss/N_batch, 'val_loss': val_loss.item(), 'val_accuracy': val_accuracy})
        
    
        
    return history