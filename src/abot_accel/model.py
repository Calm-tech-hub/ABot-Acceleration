"""One loader, shared weights, two execution backends."""
import torch
from abot_recon.config import InferenceConfig
from abot_recon.model import ReleasedABotReconModel
from .compression.network import CompressedABot
from .compression.plan import CompressionPlan


@torch.inference_mode()
def load_model(removed=16, backend='native', weights_dir=None, checkpoint=None):
    if backend not in {'native', 'optimized'}:
        raise ValueError('backend must be native or optimized')
    if backend == 'optimized' and removed != 16:
        raise ValueError('The optimized backend is validated for removed=16 only')
    if checkpoint is not None and backend != 'native':
        raise ValueError('Fine-tuned checkpoints currently use --backend native')
    plan = CompressionPlan.load(removed, weights_dir)
    torch.set_num_threads(4)
    torch.manual_seed(20261105)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = InferenceConfig(checkpoint=plan.base_weights,
                             device='cpu' if backend == 'optimized' else 'cuda',
                             attention_backend='paged', output_points=True,
                             output_confidence=True, loop_closure=False)
    if checkpoint is None:
        model = ReleasedABotReconModel(config, network_class=CompressedABot).network.eval()
        model.configure_compression(plan.cuts, plan.matrices())
    else:
        from .training.model import load_finetuned_model
        model = load_finetuned_model(checkpoint, plan)
    if backend == 'optimized':
        # Compression never imports this package. Optimization is a loader-level option.
        from .engineering.runtime import enable
        storage = enable(model, plan)
    else:
        storage = {'backend': 'native', 'parameter_bytes': sum(p.numel()*p.element_size() for p in model.parameters())}
    storage['removed_blocks'] = sorted(model.removed_blocks)
    storage['compensation_bytes'] = sum(t.numel()*t.element_size() for t in model.compensation.state_dict().values())
    return model, plan, storage
