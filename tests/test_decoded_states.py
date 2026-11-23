import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.decode_saved_states import decode_states, validate_inputs
from scripts.analyze_decoded_states import analyze, write


class SavedStatesTests(unittest.TestCase):
    def test_layout_and_mock_mano_decoder(self):
        states = np.zeros((4, 108), np.float32)
        states[:, :6] = 1
        states[:, 54:60] = 1
        states[:, 51] = .2
        states[:, 105] = .3
        confidence = np.ones((4, 2), np.float32)
        beta = np.zeros(20, np.float32)

        def fk_frame(state, beta_slice, layer, rot_column=True):
            points = np.zeros((16, 3), np.float32)
            points[:, 0] = state[51] + layer
            return None, points, None, None

        joints, valid = decode_states(states, confidence, beta, (1, 2), fk_frame)
        self.assertEqual(joints.shape, (4, 2, 16, 3))
        self.assertTrue(valid.all())
        self.assertAlmostEqual(joints[0, 0, 0, 0], 1.2)
        self.assertAlmostEqual(joints[0, 1, 0, 0], 2.3)

    def test_validate_inputs_and_nonuniform_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            states = root / 'states.npz'
            frontend = root / 'frontend.npz'
            np.savez_compressed(states, pred_world=np.ones((3,108)), proposal=np.ones((3,108)), proposal_conf=np.ones((3,2)))
            np.savez_compressed(frontend, betas=np.zeros(20), timestamps_ms=[100, 133, 240])
            self.assertEqual(validate_inputs(states, frontend)[-1][-1], 240)

    def test_disagreement_is_not_accuracy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = np.zeros((4,2,16,3), np.float32)
            b = a.copy()
            a[:,0,:,0] = .5
            b[:,1,:,0] = .2
            z = root / 'decoded.npz'
            np.savez_compressed(z, pred_joints16=a, proposal_joints16=b,
                                pred_valid=np.ones((4,2)), proposal_valid=np.ones((4,2)),
                                timestamp_sec=[0, .03, .1, .2], metric_scale_verified=False)
            summary, rows = analyze(z)
            self.assertFalse(summary['ground_truth_used'])
            self.assertEqual(summary['hands']['left']['mean_joint_disagreement_raw']['mean'], .5)
            self.assertAlmostEqual(summary['hands']['right']['wrist_disagreement_raw']['mean'], .2, places=6)
            self.assertEqual(len(rows), 8)
            write(summary, rows, root / 'result')
            self.assertTrue((root / 'result' / 'joint_disagreement.png').exists())
            self.assertTrue((root / 'result' / 'REPORT.md').exists())


if __name__ == '__main__':
    unittest.main()
