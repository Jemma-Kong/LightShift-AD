from pathlib import Path
import ast,hashlib,sys
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import Wide_ResNet50_2_Weights,wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor
from run_dark_local import main

def load_cpu_detector(args, export):
    if args.device != 'cpu': raise ValueError('This fallback runs on CPU.')
    root=Path(__file__).resolve().parent
    source=root/'dark_deps/anomalib/models/image/patchcore/torch_model.py'
    with args.bank.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    if digest!=export['bank_sha256']: raise ValueError('The bank SHA-256 does not match v4.')
    torch.set_num_threads(args.threads)
    torch.hub.set_dir(str(root/'torch_home'/'hub'))
    mod=ast.parse(source.read_text(encoding='utf-8'))
    cls=next(n for n in mod.body if isinstance(n,ast.ClassDef) and n.name=='PatchcoreModel')
    methods={'generate_embedding','reshape_embedding','euclidean_dist','nearest_neighbors','compute_anomaly_score'}
    cls.bases=[]
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in methods]
    namespace={'torch':torch,'F':F}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(source),'exec'),namespace)
    core=namespace['PatchcoreModel']()
    core.layers=export['layers']
    core.num_neighbors=export['image_score_neighbors']
    core.memory_bank=torch.load(args.bank,map_location='cpu',weights_only=True)
    assert list(core.memory_bank.shape)==export['bank_shape'] and core.memory_bank.dtype==torch.float32
    assert torch.isfinite(core.memory_bank).all()
    weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1
    backbone=create_feature_extractor(wide_resnet50_2(weights=weights).eval(),{k:k for k in core.layers})
    mean=torch.tensor(weights.transforms().mean)[None,:,None,None]
    std=torch.tensor(weights.transforms().std)[None,:,None,None]
    x=torch.arange(-16,17,dtype=torch.float32)
    g=torch.exp(-x.square()/32)
    g/=g.sum()
    kernel=torch.outer(g,g)[None,None]

    @torch.inference_mode()
    def score(images):
        batch=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous()
        features={key:F.avg_pool2d(value,3,1,1) for key,value in backbone((batch-mean)/std).items()}
        embedding=core.reshape_embedding(core.generate_embedding(features))
        scores,locations=core.nearest_neighbors(embedding,1)
        scores=scores.reshape(len(images),-1)
        locations=locations.reshape(len(images),-1)
        values=core.compute_anomaly_score(scores,locations,embedding).numpy()
        grid=F.interpolate(scores.reshape(len(images),1,32,32),size=(256,256))
        maps=F.conv2d(F.pad(grid,(16,16,16,16),mode='reflect'),kernel)[:,0].numpy()
        assert np.isfinite(values).all() and np.isfinite(maps).all()
        return list(zip(values.tolist(),maps,strict=True))

    return score, {'bank_sha256':digest,'engine':'Anomalib 2.2 PatchCore methods, local CPU',
                   'python':sys.version,'torch':str(torch.__version__),
                   'anomalib_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                   'cpu_runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

if __name__=='__main__':
    main(load_cpu_detector)
