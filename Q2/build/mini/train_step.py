import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json
exec(open('export.py').read().split("torch.manual_seed(0); head=MiniCNN()")[0])   # data + model defs
torch.manual_seed(0); head=MiniCNN()
def fwd(x):
    a=F.relu(head.conv1(x)); b=F.max_pool1d(a,2); c=F.relu(head.conv2(b)); d=F.max_pool1d(c,2); return head.fc2(F.relu(head.fc1(d.flatten(1))))
Xtr=X[tr].unsqueeze(1); ytr=y[tr]; Xva=X[va].unsqueeze(1); yva=y[va]
opt=torch.optim.Adam(head.parameters(),lr=1e-2); crit=nn.CrossEntropyLoss()
R=lambda t: np.round(t.detach().numpy().astype(float),4).tolist()
# --- step 1 in detail
head.train(); opt.zero_grad()
logits=fwd(Xtr); loss=crit(logits,ytr)
p=F.softmax(logits,1)
one=dict(logits=R(logits[0]), probs=R(p[0]), label=int(ytr[0]), ce=round(float(-torch.log(p[0,ytr[0]])),4))
per=F.cross_entropy(logits,ytr,reduction='none')
w_before=head.fc2.bias.detach().clone()
loss.backward()
g=head.fc2.bias.grad.clone()
opt.step()
w_after=head.fc2.bias.detach().clone()
step1=dict(batch_shape=list(Xtr.shape), logits_shape=list(logits.shape), loss=round(loss.item(),4), per_sample_first5=R(per[:5]), mean_check=round(per.mean().item(),4),
           fc2_bias_before=R(w_before), fc2_bias_grad=R(g), fc2_bias_after=R(w_after), delta=R(w_after-w_before),
           n_params=sum(q.numel() for q in head.parameters()), grads_shapes={n:list(q.grad.shape) for n,q in head.named_parameters()})
# --- rest of training, log curve
curve=[]
for e in range(300):
    if e>0:
        head.train(); opt.zero_grad(); loss=crit(fwd(Xtr),ytr); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad(): vl=crit(fwd(Xva),yva).item(); acc=(fwd(Xva).argmax(1)==yva).float().mean().item()
    curve.append([e+1, round(loss.item(),4), round(vl,4), round(acc,3)])
out=dict(one=one, step1=step1, curve=curve, n_train=len(tr), n_val=len(va), n_test=len(te))
json.dump(out,open('train.json','w'))
print(json.dumps(dict(one=one, step1=step1),indent=0)[:2500]); print([c for c in curve if c[0] in (1,2,3,5,10,20,50,100,300)])
