"""Contrôles des expériences isolées, sans téléchargement ni données officielles."""
from pathlib import Path
import tempfile
import unittest
import torch
from ianimaux.comparison_models import ARCHITECTURES,build_comparison_model,load_comparison_checkpoint

class ComparisonModelTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_all_architectures_have_two_outputs_and_frozen_extractor(self):
        for name in ARCHITECTURES:
            with self.subTest(architecture=name):
                model=build_comparison_model(name,pretrained=False).train()
                self.assertFalse(model.features.training)
                self.assertTrue(model.classifier.training)
                self.assertTrue(all(not p.requires_grad for p in model.features.parameters()))
                before={n:b.clone() for n,b in model.features.named_buffers()}
                images=torch.randn(2,3,224,224)
                logits=model(images)
                self.assertEqual(tuple(logits.shape),(2,2))
                logits.sum().backward()
                self.assertTrue(any(p.grad is not None for p in model.classifier.parameters()))
                self.assertTrue(all(p.grad is None for p in model.features.parameters()))
                for n,b in model.features.named_buffers():self.assertTrue(torch.equal(before[n],b))
                model.eval()
                with torch.inference_mode():
                    self.assertTrue(torch.allclose(model(images),model.classifier(model.encode(images))))

    def test_checkpoint_round_trip_without_imagenet_download(self):
        model=build_comparison_model('shufflenet_v2_x1_0',False).eval()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            torch.save({'task':'additional_binary_comparison','architecture':'shufflenet_v2_x1_0',
                'class_names':['Chat','Chien'],'model_state_dict':model.state_dict()},path)
            restored,_=load_comparison_checkpoint(path)
            image=torch.randn(1,3,224,224)
            with torch.inference_mode():self.assertTrue(torch.equal(model(image),restored(image)))
