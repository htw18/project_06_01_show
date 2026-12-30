import torch

def calculate_loss(logits: torch.Tensor, labels: torch.Tensor):
    logits = logits[:,:-1,:].contiguous() # shape = [batch_size, text_length, vocabulary_size]
    labels = labels[:,1:].contiguous() # shape = [batch_size, text_length]
    labels_p = labels.clamp(min=0)
    logits = logits.log_softmax(-1)
    index = labels_p.unsqueeze(2) # shape = [batch_size, text_length, 1]
    per_token_logp = torch.gather(logits, dim=2, index=index) # shape = [batch_size, text_length, 1]
    per_token_logp = per_token_logp.squeeze(2) # shape = [batch_size, text_length]
    loss_mask = labels != -100 # shape = [batch_size, text_length]
    log_prob = torch.sum((per_token_logp * loss_mask), dim=1) # shape = [batch_size]
    return - log_prob
