import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json
from transformers import Wav2Vec2Config, Wav2Vec2Model
from sklearn.model_selection import train_test_split
torch.manual_seed(0); np.random.seed(0)
cfg = Wav2Vec2Config(conv_dim=(4,4), conv_kernel=(10,3), conv_stride=(5,2), hidden_size=8, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=16, num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2, vocab_size=10)
w2v = Wav2Vec2Model(cfg).eval()
SR,N=16000,200; FREQ={0:400,1:2000,2:5000}; rng=np.random.default_rng(0)
def make_clip(c):
    t=np.arange(N)/SR
    return (rng.uniform(0.5,1)*np.sin(2*np.pi*FREQ[c]*t+rng.uniform(0,2*np.pi))+0.05*rng.standard_normal(N)).astype(np.float32)
clips=[(make_clip(c),c) for c in range(3) for _ in range(30)]; rng.shuffle(clips)
def norm(w): return torch.tensor((w-w.mean())/(w.std()+1e-7))
def ef(w):
    with torch.no_grad(): return w2v(norm(w).unsqueeze(0)).last_hidden_state.squeeze().mean(0)
X=torch.stack([ef(w) for w,_ in clips]); y=torch.tensor([c for _,c in clips])
idx=np.arange(90); tr,te=train_test_split(idx,test_size=0.2,random_state=0); tr,va=train_test_split(tr,test_size=0.1,random_state=0)
class MiniCNN(nn.Module):
    def __init__(s,L=8,c1=4,c2=8,h=8):
        super().__init__(); s.conv1=nn.Conv1d(1,c1,3,padding=1); s.conv2=nn.Conv1d(c1,c2,3,padding=1); s.fc1=nn.Linear(c2*(L//4),h); s.fc2=nn.Linear(h,3)
torch.manual_seed(0); head=MiniCNN()
opt=torch.optim.Adam(head.parameters(),lr=1e-2)
def fwd(x):
    a=F.relu(head.conv1(x)); b=F.max_pool1d(a,2); c=F.relu(head.conv2(b)); d=F.max_pool1d(c,2); e=d.flatten(1); f=F.relu(head.fc1(e)); g=head.fc2(f); return a,b,c,d,e,f,g
for _ in range(300):
    opt.zero_grad(); F.cross_entropy(fwd(X[tr].unsqueeze(1))[-1],y[tr]).backward(); opt.step()
with torch.no_grad(): acc=(fwd(X[te].unsqueeze(1))[-1].argmax(1)==y[te]).float().mean().item()
# pick a test clip of class 1 (mid tone) for the walkthrough
k = int(te[[y[i].item() for i in te].index(1)])
wave, label = clips[k]
x = norm(wave)
R=lambda t: np.round(t.detach().numpy().astype(float),4).tolist()
with torch.no_grad():
    fe=w2v.feature_extractor.conv_layers
    h0=x.view(1,1,-1)
    c1_raw=fe[0].conv(h0)                 # dot products only
    c1_out=fe[0](h0)                      # + GELU + GroupNorm
    c2_raw=fe[1].conv(c1_out)
    c2_out=fe[1](c1_out)                  # + GELU
    hid=w2v(x.unsqueeze(0)).last_hidden_state[0]
    pooled=hid.mean(0)
    a,b,c,d,e,f,g=fwd(pooled.view(1,1,8))
    probs=F.softmax(g,1)
out=dict(
  label=label, test_acc=acc, sr=SR,
  wave=R(x),
  w2v_k1=R(fe[0].conv.weight[:,0,:]), w2v_c1_raw=R(c1_raw[0]), w2v_c1=R(c1_out[0]),
  w2v_k2=R(fe[1].conv.weight), w2v_c2_raw=R(c2_raw[0]), w2v_c2=R(c2_out[0]),
  hidden=R(hid), pooled=R(pooled),
  h_k1=R(head.conv1.weight[:,0,:]), h_b1=R(head.conv1.bias), h_c1=R(a[0]), h_p1=R(b[0]),
  h_k2=R(head.conv2.weight), h_b2=R(head.conv2.bias), h_c2=R(c[0]), h_p2=R(d[0]),
  flat=R(e[0]), fc1_w=R(head.fc1.weight), fc1_b=R(head.fc1.bias), fc1=R(f[0]),
  fc2_w=R(head.fc2.weight), fc2_b=R(head.fc2.bias), logits=R(g[0]), probs=R(probs[0]),
)
# sanity: recompute head conv1 pos 0 ch 0 and w2v conv1 raw pos 0 ch 0
k1=np.array(out['w2v_k1'][0]); print("w2v raw check", round(float(np.dot(k1,np.array(out['wave'][:10]))),4), out['w2v_c1_raw'][0][0])
pad=[0]+out['pooled']+[0]; print("head check", round(float(np.dot(out['h_k1'][0],pad[0:3])+out['h_b1'][0]),4), "pre-relu; post", out['h_c1'][0][0])
print("label",label,"pred",int(np.argmax(out['logits'])),"probs",out['probs'],"acc",acc)
json.dump(out,open('mini.json','w'))
import os; print(os.path.getsize('mini.json'))
