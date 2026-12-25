"""Rendered movement with one FOLLOW request and an independent control link."""
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep
from drive_trial import ROOT,SupervisorRuntime,load_config,factory


def main(webots):
    cfg=load_config(profile="webots")
    cfg["port"]=18860
    runtime=SupervisorRuntime(cfg,factory)
    env=dict(os.environ,TRAC_DRIVE_TRIAL="1",TRAC_CABINET_TRIAL="1",TRAC_TRIAL_PORT="18860",
             TRAC_CONTROL_SOAK="1",TRAC_RENDER_TRIAL="0")
    env["PATH"]=str(Path(sys.executable).parent)+os.pathsep+env["PATH"]
    runtime.start()
    proc=None
    armed=False
    requested=False
    healthy=False
    smallest=99.
    inside_holds=0
    try:
        proc=subprocess.Popen([webots,"--batch","--minimize","--mode=realtime","--stdout","--stderr",
                               str(ROOT/"webots/worlds/trac_cabinet.wbt")],env=env)
        started=monotonic()
        followed=None
        while monotonic()-started < 42:
            sleep(.05)
            snap,lines=runtime.read()
            for name,line in lines:
                if name=="supervisor" and ("Following" in line or "disconnected" in line):
                    print(line,flush=True)
            if not snap:
                continue
            d,health,samples,*_=snap
            if health["actuator"].state.value=="HEALTHY":
                healthy=True
            elif healthy:
                raise RuntimeError(f"Actuator stopped being healthy: {health['actuator']}")
            if runtime.output.epoch:
                raise RuntimeError("Control connection restarted")
            obs=samples.get("tracking")
            if obs and obs.payload.distance_m:
                smallest=min(smallest,obs.payload.distance_m)
                if obs.payload.distance_m <= cfg["desired_distance_m"]:
                    if d.forward_mps != 0.:
                        raise RuntimeError("Forward motion inside the one-metre hold zone")
                    inside_holds+=1
            if not requested and d.blocking_sources==("stop",):
                runtime.workers["voice"].say("follow")
                requested=True
                print("SOAK one FOLLOW",flush=True)
            if requested and not armed and runtime.engine.state.follow:
                armed=True
                followed=monotonic()
            if armed:
                if not runtime.engine.state.follow:
                    raise RuntimeError("FOLLOW was cleared during ordinary movement")
                if monotonic()-followed > 30:
                    break
        if not armed:
            raise RuntimeError("Never acquired tracking")
        print("SOAK seconds",monotonic()-followed,"epoch",runtime.output.epoch,
              "nearest tag",smallest,"inside-zone zero checks",inside_holds,"follow armed",runtime.engine.state.follow,flush=True)
    finally:
        runtime.close()
        if proc and proc.wait(timeout=20):
            raise RuntimeError("Bridge stop failed")


if __name__=="__main__":
    main(sys.argv[1])
