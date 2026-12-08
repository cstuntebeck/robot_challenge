import os, time
os.environ["CYCLONEDDS_URI"] = ('<CycloneDDS><Domain Id="any"><General><Interfaces>'
    '<NetworkInterface address="192.168.123.165" priority="default" multicast="default" />'
    '</Interfaces></General></Domain></CycloneDDS>')
import unitree_sdk2py.core.channel as _ch
_ch.ChannelConfigAutoDetermine = os.environ["CYCLONEDDS_URI"]  # SDK ignoriert sonst CYCLONEDDS_URI
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

ChannelFactoryInitialize(0)
n, last = 0, None
def cb(msg):
    global n, last
    n += 1; last = msg
sub = ChannelSubscriber("rt/lowstate", LowState_); sub.Init(cb, 10)
time.sleep(2); n0 = n; time.sleep(2)
print("LowState-Rate:", (n - n0) / 2, "Hz")
if last: print("Quaternion:", list(last.imu_state.quaternion), "mode_machine:", last.mode_machine)
else: print("Keine Daten empfangen")