"""Synthetic CUDA forward/backward/inference of the exact supplied detector, not fitting data."""
from pathlib import Path
import json,time,torch,torchvision
from detector_run import detector
BASE=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(6);torch.manual_seed(42);assert torch.cuda.is_available();start=time.monotonic();model=detector(BASE.parent/'motor_unsup_20261205/weights/resnet18-f37072fd.pth').cuda();model.train()
 for m in model.modules():
  if isinstance(m,torch.nn.BatchNorm2d):m.eval()
 images=[torch.rand(3,448,448,device='cuda') for _ in range(2)];targets=[{'boxes':torch.tensor([[200.,200.,216.,216.]],device='cuda'),'labels':torch.ones(1,dtype=torch.int64,device='cuda')},{'boxes':torch.empty((0,4),device='cuda'),'labels':torch.empty(0,dtype=torch.int64,device='cuda')}];losses=model(images,targets);loss=sum(losses.values());assert torch.isfinite(loss);loss.backward();model.eval()
 with torch.no_grad():pred=model(images[:1])[0]
 assert torch.isfinite(pred['scores']).all()
 result={'synthetic_only':True,'real_dataset_images_read':0,'trained_weights_used_in_formal_folds':False,'torch':torch.__version__,'torchvision':torchvision.__version__,'gpu':torch.cuda.get_device_name(0),'cuda_forward_backward_roi_align_nms':'passed','losses':{k:float(v.detach()) for k,v in losses.items()},'predictions':len(pred['scores']),'max_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds':time.monotonic()-start}
 (BASE/'gpu_ops_smoke.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print('CUDA_DETECTOR_SMOKE_COMPLETE',result,flush=True)
if __name__=='__main__':main()
