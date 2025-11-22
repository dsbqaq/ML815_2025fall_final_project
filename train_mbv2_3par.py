#!/usr/bin/env python3

import argparse, os, time, math, json, random, threading
from typing import List, Optional

import torch, torch.nn as nn, torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms, models

# ---------- NVML GPU monitor (robust) ----------
class GPUMonitor(threading.Thread):
    def __init__(self, gpu_indices, outfile_csv: Optional[str], interval=1.0):
        super().__init__(daemon=True)
        self.gpu_indices = list(gpu_indices)
        self.interval = interval
        self.outfile_csv = outfile_csv
        self.samples = []  # dict(ts, gpu, util, mem_used, mem_total)
        self._stop_evt = threading.Event()       # avoid name clash with Thread._stop()
        self.physical_ids = None
        vis = os.environ.get('CUDA_VISIBLE_DEVICES')
        if vis:
            try:
                self.physical_ids = [int(x) for x in vis.split(',') if x.strip()!='']
            except Exception:
                self.physical_ids = None
        try:
            import pynvml as _p
            _p.nvmlInit()
            self.pynvml = _p
            self.nvml_ok = True
        except Exception:
            self.pynvml = None
            self.nvml_ok = False

    def run(self):
        f = open(self.outfile_csv, 'w') if self.outfile_csv else None
        if f:
            f.write('ts,gpu,util_percent,mem_used_MiB,mem_total_MiB\n')
        while not self._stop_evt.is_set():
            ts = time.time()
            for i in self.gpu_indices:
                util, mu, mt = self._query_one(i)
                self.samples.append(dict(ts=ts, gpu=i, util=util, mem_used=mu, mem_total=mt))
                if f:
                    f.write(f'{ts},{i},{util},{mu},{mt}\n')
            if f:
                f.flush()
            self._stop_evt.wait(self.interval)
        if f:
            f.close()

    def _query_one(self, logical_idx):
        if self.nvml_ok:
            try:
                phys = self.physical_ids[logical_idx] if self.physical_ids else logical_idx
                h = self.pynvml.nvmlDeviceGetHandleByIndex(phys)
                u = self.pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                m = self.pynvml.nvmlDeviceGetMemoryInfo(h)
                return float(u), float(m.used)/1048576.0, float(m.total)/1048576.0
            except Exception:
                pass
        # Fallback
        try:
            torch.cuda.synchronize()
            mu = torch.cuda.memory_allocated(logical_idx)/(1024**2)
            mt = torch.cuda.get_device_properties(logical_idx).total_memory/(1024**2)
        except Exception:
            mu, mt = 0.0, 0.0
        return -1.0, float(mu), float(mt)

    def stop(self):
        self._stop_evt.set()

    def summary(self):
        if not self.samples:
            return {}
        from collections import defaultdict
        s = defaultdict(lambda:{'util':[],'mem_used':[],'mem_total':[]})
        for r in self.samples:
            s[r['gpu']]['util'].append(r['util'])
            s[r['gpu']]['mem_used'].append(r['mem_used'])
            s[r['gpu']]['mem_total'].append(r['mem_total'])
        out = {}
        for g,v in s.items():
            util_vals = [x for x in v['util'] if x>=0]
            out[g] = dict(
                util_avg=(sum(util_vals)/len(util_vals)) if util_vals else None,
                mem_used_avg=sum(v['mem_used'])/len(v['mem_used']) if v['mem_used'] else None,
                mem_used_max=max(v['mem_used']) if v['mem_used'] else None,
                mem_total=v['mem_total'][0] if v['mem_total'] else None
            )
        return out

# ---------- helpers ----------
def seed_everything(seed=42):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_devices(devices_str: str) -> List[torch.device]:
    ids = [int(x) for x in devices_str.split(',')] if devices_str else [0,1]
    return [torch.device('cuda', i) for i in ids]

def init_ddp():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        dist.init_process_group(backend='nccl', init_method='env://')
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        return True, dist.get_rank(), dist.get_world_size(), local_rank
    return False, 0, 1, 0

def all_reduce_tensor(t: torch.Tensor, op=dist.ReduceOp.SUM):
    if dist.is_available() and dist.is_initialized():
        tt = t.clone()
        dist.all_reduce(tt, op=op)
        return tt
    return t

# ---------- data ----------
def build_dataloaders(args, world, rank):
    if args.dataset == 'cifar10':
        Dataset, num_classes = datasets.CIFAR10, 10
        mean, std = (0.4914,0.4822,0.4465), (0.2023,0.1994,0.2010)
    else:
        Dataset, num_classes = datasets.CIFAR100, 100
        mean, std = (0.5071,0.4867,0.4408), (0.2675,0.2565,0.2761)

    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    tf_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    # Offline-friendly: do NOT try to download
    train_set = Dataset(root=args.data, train=True, transform=tf_train, download=False)
    if world>1 and dist.is_initialized(): dist.barrier()
    test_set  = Dataset(root=args.data, train=False, transform=tf_test, download=False)

    if world>1 and dist.is_initialized():
        train_s = DistributedSampler(train_set, num_replicas=world, rank=rank, shuffle=True)
        test_s  = DistributedSampler(test_set,  num_replicas=world, rank=rank, shuffle=False)
    else:
        train_s = test_s = None

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=(train_s is None),
                              sampler=train_s, num_workers=args.workers, pin_memory=True, persistent_workers=True)
    test_loader  = DataLoader(test_set,  batch_size=256, shuffle=False, sampler=test_s,
                              num_workers=args.workers, pin_memory=True, persistent_workers=True)
    return train_loader, test_loader, num_classes, train_s

# ---------- models ----------
def build_mbv2_sequential(num_classes: int) -> nn.Sequential:
    m = models.mobilenet_v2(num_classes=num_classes)
    layers = [blk for blk in m.features]
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(1), m.classifier]
    return nn.Sequential(*layers)

class ModelParallelWrapper(nn.Module):
    def __init__(self, seq_model: nn.Sequential, devices: List[torch.device], mp_split: int):
        super().__init__(); assert len(devices)>=2
        mods = list(seq_model.children()); assert 1<=mp_split<len(mods)
        self.dev0, self.dev1 = devices[0], devices[1]
        self.part0 = nn.Sequential(*mods[:mp_split]).to(self.dev0)
        self.part1 = nn.Sequential(*mods[mp_split:]).to(self.dev1)
    def forward(self, x):
        x = x.to(self.dev0, non_blocking=True); x = self.part0(x)
        x = x.to(self.dev1, non_blocking=True); x = self.part1(x)
        return x

def build_pipeline_model(seq_model, devices, pp_chunks, balance=None):
    try:
        from torchgpipe import GPipe
        n = len(list(seq_model.children())); k = len(devices)
        if balance is None:
            base, rem = n//k, n%k
            balance = [base+(1 if i<rem else 0) for i in range(k)]
        pipe = GPipe(seq_model, balance=balance, chunks=pp_chunks, devices=devices, checkpoint='never')
        return pipe, 'torchgpipe', balance
    except Exception:
        from torch.distributed.pipeline.sync import Pipe
        mods = list(seq_model.children())
        parts, idx = [], 0
        if balance is None:
            n = len(mods); k = len(devices); base, rem = n//k, n%k
            balance = [base+(1 if i<rem else 0) for i in range(k)]
        for i,b in enumerate(balance):
            part = nn.Sequential(*mods[idx:idx+b]).to(devices[i]); parts.append(part); idx+=b
        return Pipe(nn.Sequential(*parts), chunks=pp_chunks), 'torch.pipe', balance

# ---------- eval ----------
@torch.no_grad()
def evaluate(model, loader, criterion, use_amp=False, channels_last=False, device=None):
    model.eval()
    # accumulators must live on a single device (for DDP with NCCL, keep on GPU 0)
    acc_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    total_loss = torch.zeros(1, device=acc_device)
    total_correct = torch.zeros(1, device=acc_device)
    total_samples = torch.zeros(1, device=acc_device)
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    for images, targets in loader:
        images = images.to(device or 'cuda', non_blocking=True)
        targets = targets.to(device or 'cuda', non_blocking=True)
        if channels_last: images = images.to(memory_format=torch.channels_last)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            outputs = model(images)
            # Align targets to outputs' device before computing loss
            if targets.device != outputs.device:
                targets = targets.to(outputs.device, non_blocking=True)
            loss = criterion(outputs, targets)

        # Move reductions to accumulator device to avoid cross-device adds
        total_loss += loss.detach().to(total_loss.device)
        correct = (outputs.argmax(1)==targets).sum().to(total_correct.device)
        total_correct += correct
        total_samples += torch.tensor(images.size(0), device=total_samples.device)

    # Reduce across processes if needed
    total_loss = all_reduce_tensor(total_loss)
    total_correct = all_reduce_tensor(total_correct)
    total_samples = all_reduce_tensor(total_samples)

    return (total_loss/total_samples).item(), (total_correct/total_samples*100.0).item()

# ---------- train ----------
def train_one_epoch(model, loader, optimizer, scaler, criterion, epoch, args, *,
                    sampler=None, device=None, counters=None, rank=0, world=1,
                    jsonl_writer=None):
    model.train()
    if sampler is not None: sampler.set_epoch(epoch)
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    running = 0.0; seen_local = 0
    t0 = time.time()
    for images, targets in loader:
        images = images.to(device or 'cuda', non_blocking=True)
        targets = targets.to(device or 'cuda', non_blocking=True)
        if args.channels_last: images = images.to(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.amp, dtype=amp_dtype):
            logits = model(images)
            # Align targets to logits device for pipeline/model
            if targets.device != logits.device:
                targets = targets.to(logits.device, non_blocking=True)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs_local = targets.size(0)
        seen_local += bs_local
        running += loss.item()*bs_local

        # global sample counter (for accurate wall_time@K)
        bs_t = torch.tensor([bs_local], device=targets.device)
        bs_glob = int(all_reduce_tensor(bs_t).item())
        if counters is not None:
            before = counters['global_samples']; after = before + bs_glob
            if (not counters['reached']) and after >= counters['target']:
                counters['reached'] = True
                counters['wall_time_to_k'] = time.time() - counters['t0']
                counters['loss_at_k'] = float(loss.item())
            counters['global_samples'] = after

    if torch.cuda.is_available(): torch.cuda.synchronize()
    epoch_time = time.time() - t0

    # global throughput (samples/s)
    seen_t = torch.tensor([seen_local], device=targets.device)
    seen_all = float(all_reduce_tensor(seen_t).item())
    throughput = seen_all / epoch_time

    if (rank==0) and jsonl_writer:
        jsonl_writer.write(json.dumps(dict(
            epoch=epoch+1, train_loss=running/max(1,seen_local),
            epoch_time=epoch_time, throughput=throughput,
            cumulative_samples=counters['global_samples'],
            wall_time_to_k=counters['wall_time_to_k'],
            loss_at_k=counters['loss_at_k'],
        ))+"\n"); jsonl_writer.flush()

    return running/max(1,seen_local), epoch_time, throughput

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parallel', type=str, default='data', choices=['data','pipeline','model'])
    ap.add_argument('--data', type=str, default='./data')
    ap.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10','cifar100'])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=128, help='DDP: per-GPU; Pipeline/Model: global')
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--momentum', type=float, default=0.9)
    ap.add_argument('--weight-decay', type=float, default=5e-4)
    ap.add_argument('--warmup-epochs', type=int, default=5)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--sync-bn', action='store_true')
    ap.add_argument('--channels-last', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    # parallel specifics
    ap.add_argument('--devices', type=str, default='0,1')
    ap.add_argument('--pp-chunks', type=int, default=4)
    ap.add_argument('--pp-balance', type=str, default=None)  # e.g., "12,10"
    ap.add_argument('--mp-split', type=int, default=14)
    # logging / targets
    ap.add_argument('--samples-target', type=int, default=50000)
    ap.add_argument('--logdir', type=str, default='./logs')
    ap.add_argument('--run-name', type=str, default=None)
    args = ap.parse_args()

    seed_everything(args.seed); torch.backends.cudnn.benchmark = True

    is_dist, rank, world, local_rank = init_ddp() if args.parallel=='data' else (False,0,1,0)

    os.makedirs(args.logdir, exist_ok=True)
    run_name = args.run_name or f"{args.parallel}_t{int(time.time())}"
    my_logdir = os.path.join(args.logdir, run_name)
    if rank==0: os.makedirs(my_logdir, exist_ok=True)

    # data
    train_loader, test_loader, num_classes, train_sampler = build_dataloaders(args, world, rank)

    # model
    if args.parallel=='data':
        device = torch.device('cuda', local_rank)
        base = models.mobilenet_v2(num_classes=num_classes)
        if args.sync_bn and world>1:
            base = nn.SyncBatchNorm.convert_sync_batchnorm(base)
        base = base.to(device)
        if world>1:
            from torch.nn.parallel import DistributedDataParallel as DDP
            base = DDP(base, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, find_unused_parameters=False)
        model, single_device = base, device
        gpu_indices = [local_rank]
    elif args.parallel=='pipeline':
        devices = get_devices(args.devices); seq = build_mbv2_sequential(num_classes)
        balance = [int(x) for x in args.pp_balance.split(',')] if args.pp_balance else None
        pipe_model, backend, balance = build_pipeline_model(seq, devices, args.pp_chunks, balance)
        print(f"[pipeline] backend={backend}, devices={devices}, chunks={args.pp_chunks}, balance={balance}")
        model, single_device, gpu_indices = pipe_model, None, [d.index for d in devices]
    else:
        devices = get_devices(args.devices); seq = build_mbv2_sequential(num_classes)
        mp_model = ModelParallelWrapper(seq, devices, args.mp_split)
        print(f"[model-parallel] devices={devices}, split_index={args.mp_split}")
        model, single_device, gpu_indices = mp_model, devices[-1], [d.index for d in devices]

    # optim / sched / loss
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs: return float(epoch+1)/float(max(1,args.warmup_epochs))
        t = (epoch-args.warmup_epochs)/float(max(1,args.epochs-args.warmup_epochs))
        return 0.5*(1+math.cos(math.pi*t))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss().to(single_device if single_device is not None else 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # counters / files
    counters = dict(global_samples=0, target=args.samples_target, reached=False, wall_time_to_k=None, loss_at_k=None, t0=time.time())
    jsonl_path = os.path.join(my_logdir, f"metrics_rank{rank}.jsonl")
    jsonl_writer = open(jsonl_path, 'w') if rank==0 else None
    gpu_csv = os.path.join(my_logdir, f"gpu_rank{rank}.csv")
    gpu_mon = GPUMonitor(gpu_indices, gpu_csv if rank==0 else None, interval=1.0)
    gpu_mon.start()

    # train
    best = 0.0
    for ep in range(args.epochs):
        if rank==0:
            print(f"\nEpoch {ep+1}/{args.epochs} | lr={optimizer.param_groups[0]['lr']:.5f}")
        tr_loss, t_epoch, thpt = train_one_epoch(model, train_loader, optimizer, scaler, criterion, ep, args,
                                                 sampler=train_sampler, device=single_device, counters=counters,
                                                 rank=rank, world=world, jsonl_writer=jsonl_writer)
        scheduler.step()
        val_loss, val_acc = evaluate(model, test_loader, criterion, use_amp=args.amp, channels_last=args.channels_last, device=single_device)
        if rank==0:
            print(f"train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.2f}% | epoch_time={t_epoch:.2f}s | throughput={thpt:.1f}/s | cum_samples={counters['global_samples']}")
        if rank==0 and val_acc>best:
            best = val_acc
            sd = model.module.state_dict() if hasattr(model,'module') else model.state_dict()
            os.makedirs(os.path.join(my_logdir,'ckpt'), exist_ok=True)
            torch.save({'epoch':ep+1,'best_acc':best,'args':vars(args),'state_dict':sd},
                       os.path.join(my_logdir, 'ckpt', f"mbv2_{args.parallel}_best.pt"))

    # finalize
    gpu_mon.stop(); gpu_mon.join()
    gpu_summary = gpu_mon.summary() if rank==0 else {}
    if jsonl_writer: jsonl_writer.close()

    if rank==0:
        last_thpt = None
        try:
            with open(jsonl_path) as f:
                last = None
                for line in f: last = json.loads(line)
            if last: last_thpt = last.get('throughput', None)
        except Exception:
            pass
        summary = dict(
            run_name=run_name, parallel=args.parallel, samples_target=args.samples_target,
            wall_time_to_k=counters['wall_time_to_k'], loss_at_k=counters['loss_at_k'],
            throughput_last_epoch=last_thpt,
            gpu_summary=gpu_summary
        )
        with open(os.path.join(my_logdir, 'summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"[summary] saved to {os.path.join(my_logdir,'summary.json')}")

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

if __name__ == '__main__':
    main()
