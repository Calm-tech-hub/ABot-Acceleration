"""CPU checks for boundary alignment, averaging, gradients and hook cleanup."""
import sys
from pathlib import Path
from contextlib import nullcontext
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from abot_accel.training.distillation import BoundaryTeacher, feature_loss, forward_with_local_kd

class Teacher(torch.nn.Module):
    patch_start_idx=1
    _decoder_override=BoundaryTeacher._decoder_override
    def __init__(self):
        super().__init__();self.decoder=torch.nn.ModuleList([torch.nn.Identity() for _ in range(5)])
    def forward(self,images,**kwargs):
        assert not torch.is_grad_enabled()
        x=images.reshape(2,6,3)
        self._decoder_override(2,x*2,4,3)
        self._decoder_override(4,x*3,4,3)
        return {'backbone_features':images*3}
class Student(torch.nn.Module):
    def __init__(self):
        super().__init__();self.compensation=torch.nn.ModuleDict({'1':torch.nn.Linear(3,3),'3':torch.nn.Linear(3,3)})
    def forward(self,x,**kwargs):
        x=self.compensation['1'](x);x=self.compensation['3'](x)
        return {'backbone_features':x}
class Accelerator:
    def autocast(self):return nullcontext()
class Tests(unittest.TestCase):
    def test_loss_and_gradients(self):
        torch.manual_seed(7);s=Student();t=Teacher().eval();x=torch.randn(4,3,3)
        a=s.compensation['1'](x);b=s.compensation['3'](a)
        expected=(feature_loss(a,x*2,1)+feature_loss(b,x*3,1))/2
        grads=torch.autograd.grad(expected,tuple(s.parameters()))
        for _ in range(2):
            s.zero_grad();pred,target,local=forward_with_local_kd(t,s,s,x,Accelerator())
            torch.testing.assert_close(local,expected)
            self.assertFalse(target.requires_grad)
            self.assertIsNone(t.boundary_targets)
            self.assertTrue(all(not m._forward_hooks for m in s.compensation.values()))
            local.backward()
            for p,g in zip(s.parameters(),grads):torch.testing.assert_close(p.grad,g)
    def test_exception_cleanup(self):
        s=Student();t=Teacher()
        def fail(*args,**kwargs):raise RuntimeError('student failure')
        with self.assertRaisesRegex(RuntimeError,'student failure'):
            forward_with_local_kd(t,fail,s,torch.randn(4,3,3),Accelerator())
        self.assertIsNone(t.boundary_targets)
        self.assertTrue(all(not m._forward_hooks for m in s.compensation.values()))
if __name__=='__main__':unittest.main()
