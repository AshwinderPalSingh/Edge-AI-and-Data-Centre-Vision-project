#!/usr/bin/env python3
"""Regression tests for the camera-only clearance query."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/leftdrive_ros"))

from leftdrive_ros.city_driver import Track, bypass_conflicts
from leftdrive_ros.clearance import Clearance, Detectability, PassQuery, View, projected_box, view_features
from leftdrive_ros.geometry import Camera


class ClearanceTest(unittest.TestCase):
    def setUp(self):
        self.position=np.zeros(2)
        self.direction=np.array([1.,0.])
        self.query=PassQuery(self.position,self.direction,-3.7,8.,22.,25.,2.,75.)
        self.assessor=Clearance(Detectability([8.,0.,0.,0.,0.],threshold=.1))

    def observe(self, stamp):
        self.assessor.observe(dict(stamp=stamp,vehicles=[],traffic_crop=True),self.position,0.)

    def test_repeated_observations_and_timeout(self):
        self.observe(10.)
        self.assertEqual(self.assessor.assess(self.query,10.1)["state"],"unknown")
        self.observe(10.3)
        self.assertEqual(self.assessor.assess(self.query,10.4)["state"],"clear")
        self.assertEqual(self.assessor.assess(self.query,10.8)["state"],"unknown")
        self.assertEqual(self.assessor.assess(self.query,10.8,occupied=True)["state"],"occupied")

    def test_future_frame_does_not_clear_pass(self):
        self.observe(10.)
        self.observe(10.4)
        self.assertEqual(self.assessor.assess(self.query,10.2)["state"],"unknown")

    def test_unknown_junction_ingress(self):
        query=PassQuery(self.position,self.direction,-3.7,8.,22.,25.,2.,32.)
        self.observe(10.)
        self.observe(10.3)
        report=self.assessor.assess(query,10.4)
        self.assertEqual(report["state"],"unknown")
        self.assertTrue(report["junction_ingress"])

    def test_occluding_pixels_do_not_support_clearance(self):
        camera=Camera()
        points=np.array([[28.,-3.7]])
        bounds,_=projected_box(camera,points)
        left,top,right,bottom=bounds[0]
        occluder=(left-10,top-10,right+10,bottom+10,12.)
        hidden=View(0.,self.position,0.,(occluder,),True)
        visible=View(0.,self.position,0.,(),True)
        self.assertEqual(view_features(camera,points,hidden)[0,1],0.)
        self.assertEqual(view_features(camera,points,visible)[0,1],1.)

    def test_moving_conflict_and_lead_exclusion(self):
        points=np.array([[15.,-3.7],[23.,-3.7]])
        arrivals=np.array([2.,4.])
        oncoming=Track(np.array([32.,-3.7]),0.,0.,velocity=np.array([-4.,0.]))
        self.assertTrue(bypass_conflicts([oncoming],points,arrivals,self.direction))
        self.assertFalse(bypass_conflicts([oncoming],points,arrivals,self.direction,lead=oncoming))


if __name__ == "__main__":
    unittest.main()
