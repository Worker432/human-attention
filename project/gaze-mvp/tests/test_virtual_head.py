import unittest
from virtual_head import VirtualHead

class VirtualHeadTests(unittest.TestCase):
    def test_direction_limits_and_maximum_speed(self):
        head=VirtualHead();head.feed((1,0),0,0);head.tick(0)
        previous=head.angles.copy()
        for step in range(1,121):
            now=step/60;head.feed((1,0),0,now);head.tick(now)
            self.assertLessEqual(abs(head.angles[0]-previous[0]),head.speed/60+1e-8)
            self.assertLessEqual(abs(head.angles[1]-previous[1]),head.speed/60+1e-8)
            self.assertLessEqual(abs(head.angles[0]),60);self.assertLessEqual(abs(head.angles[1]),35)
            previous=head.angles.copy()
        self.assertGreater(head.angles[0],0);self.assertGreater(head.angles[1],0)
        self.assertAlmostEqual(head.angles[0],30,places=3)
    def test_stale_target_or_lost_preview_stops_without_recentering(self):
        head=VirtualHead();head.feed((.9,.2),0,0);head.tick(0);head.tick(.1)
        angles=head.angles.copy()
        self.assertFalse(head.tick(1));self.assertEqual(head.angles,angles)
        head.feed((.1,.8),4,1);self.assertFalse(head.tick(1.1));self.assertEqual(head.angles,angles)
        head.feed(None,None,2);self.assertFalse(head.tick(2.1))
    def test_deadzone_and_invalid_point(self):
        head=VirtualHead();head.feed((.51,.49),0,0);self.assertEqual(head.target,[0,0])
        head.feed((float('nan'),.5),0,0);self.assertFalse(head.active)

if __name__=='__main__':unittest.main()
