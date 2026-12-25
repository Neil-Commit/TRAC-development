from queue import Queue
from threading import Thread,Event
from time import monotonic,sleep
import pytest
from control_link import ControlLink
from trac_phase3.registry import load_config
from trac_phase3.actuators.webots import Webots
from trac_phase3.contracts import ActuatorCommand,DrawerFeedback,State,Intent,HOLD
from trac_phase3.arbiter import DecisionEngine
from trac_phase3.wire import REPLY,decode_reply,ZERO
from test_supervisor import track,say,health,workshop
from test_io import wait_for


def test_control_remains_healthy_without_any_camera_images():
    cfg=dict(load_config(profile="webots"),port=0,camera_width=16,camera_height=16)
    server=Webots(cfg,Queue(1))
    server.connect()
    link=ControlLink(server.server.getsockname())
    link.camera_address=server.camera_server.getsockname()
    end=Event()
    def telemetry():
        while not end.is_set():
            link.feedback=DrawerFeedback(monotonic(),supported=False)
            end.wait(.01)
    feed=Thread(target=telemetry,daemon=True)
    receiver=Thread(target=link.run,daemon=True)
    feed.start()
    receiver.start()
    try:
        wait_for(lambda:server.health().state==State.HEALTHY)
        server.apply(ActuatorCommand(1,.2,0.,monotonic()+.25))
        wait_for(lambda:link.speeds(monotonic())==(2.,2.))
        sleep(.65)
        assert server.health().state==State.HEALTHY and server.epoch==0
        assert server.frames.empty()
        assert link.speeds(monotonic())==ZERO
        end.set()
        feed.join(1)
        sleep(.52)
        assert server.health().state==State.STALE
        assert server.epoch==0
    finally:
        end.set()
        link.done.set()
        receiver.join(1)
        server.close()


def test_large_camera_frame_roundtrip_with_partial_reads():
    import socket
    from trac_phase3.wire import receive
    from trac_phase3.cameras.webots import decode_image
    w, h = 1280, 720
    pixels = bytes((10, 40, 90, 255)) * (w*h)
    a, b = socket.socketpair()
    with a, b:
        sender = Thread(target=a.sendall, args=(pixels,))
        sender.start()
        received = receive(b, len(pixels), monotonic()+3.)
        sender.join(1)
        assert received == pixels
        frame = decode_image(received,w,h)
        assert frame.shape == (h,w,3) and frame[-1,-1].tolist() == [10,40,90]
        a.close()
        with pytest.raises(ConnectionError):
            receive(b, len(pixels), monotonic()+1.)


def test_expired_control_reply_holds_zero_without_a_protocol_fault():
    packet=REPLY.pack(b"CMD2",3,7,10.1,.2,0.,0,0,0,0.)
    with pytest.raises(ValueError):
        decode_reply(packet,3,10.2)
    expiry,rates,drawer,_=decode_reply(packet,3,10.2,allow_expired=True)
    assert rates==ZERO and drawer==HOLD and expiry==10.2


def cycle(e,t,intent=None,stale=False,h=None,faults=None):
    events=[] if stale else [track(t)]
    if intent:
        events.append(say(intent,t-.001))
    return e.decide(events,h or health(t),faults or {},True,t,workshop(t))


def following():
    e=DecisionEngine(load_config(profile="webots"),{"tracking":.6,"voice":1.5})
    cycle(e,10.)
    assert cycle(e,10.1,Intent.FOLLOW).motion_authorized
    return e


def test_same_session_camera_data_gap_resumes_only_after_fresh_tracking():
    e=following()
    d=cycle(e,10.8,stale=True)
    assert not d.motion_authorized and e.state.follow
    assert cycle(e,10.9).motion_authorized


@pytest.mark.parametrize("cause",["stop","fault","restart","emergency","actuator_fault"])
def test_real_stops_never_auto_resume(cause):
    e=following()
    if cause=="stop":
        cycle(e,10.8,Intent.STOP,stale=True)
    elif cause=="fault":
        cycle(e,10.8,faults={"voice":"microphone disconnected"})
    elif cause=="actuator_fault":
        e.decide([track(10.8)],health(10.8),{},True,10.8,DrawerFeedback(10.8,fault=True))
    elif cause=="restart":
        cycle(e,10.8,h=health(10.8,restart=1))
    else:
        e.state.emergency=True
        cycle(e,10.8)
        e.state.emergency=False
    assert not e.state.follow
    assert not cycle(e,10.9).motion_authorized


def test_delayed_reply_expires_motion_without_dropping_the_socket():
    import socket
    from trac_phase3.wire import TELEMETRY,receive,unpack_telemetry
    server=socket.socket()
    server.bind(("127.0.0.1",0))
    server.listen(1)
    link=ControlLink(server.getsockname())
    link.camera_run=lambda:None
    link.feedback=DrawerFeedback(monotonic(),supported=False)
    delayed=Event()
    continued=Event()
    def peer():
        try:
            with server.accept()[0] as client:
                expiry=0.
                for index in range(1,10):
                    seq,_=unpack_telemetry(receive(client,TELEMETRY.size,monotonic()+1))
                    if index==1:
                        expiry=monotonic()+.2
                        v=.2
                    elif index==2:
                        delayed.set()
                        sleep(.45)
                        v=.2
                    else:
                        expiry=monotonic()+.25
                        v=0.
                        continued.set()
                    client.sendall(REPLY.pack(b"CMD2",seq,index,expiry,v,0.,0,0,0,0.))
        except (ConnectionError,TimeoutError,OSError):
            pass
    worker=Thread(target=peer,daemon=True)
    receiver=Thread(target=link.run,daemon=True)
    worker.start()
    receiver.start()
    try:
        wait_for(lambda:link.speeds(monotonic())==(2.,2.))
        assert delayed.wait(1)
        sleep(.25)
        assert link.connected and link.speeds(monotonic())==ZERO
        assert continued.wait(1)
        assert link.connected
    finally:
        link.done.set()
        receiver.join(1)
        worker.join(1)
        server.close()


def test_automatic_data_recovery_is_rejected_by_hardware_profile():
    from trac_phase3.registry import validate_profile
    cfg=load_config(profile="pi-uart")
    with pytest.raises(ValueError):
        validate_profile(dict(cfg,resume_after_data_gap=True))


def test_other_world_camera_is_rejected_without_breaking_control():
    import socket
    from trac_phase3.wire import CHANNEL
    cfg=dict(load_config(profile="webots"),port=0,camera_width=16,camera_height=16)
    server=Webots(cfg,Queue(1))
    server.connect()
    link=ControlLink(server.server.getsockname())
    link.camera_run=lambda:None
    end=Event()
    def telemetry():
        while not end.is_set():
            link.feedback=DrawerFeedback(monotonic(),supported=False)
            end.wait(.01)
    feed=Thread(target=telemetry,daemon=True)
    control=Thread(target=link.run,daemon=True)
    feed.start()
    control.start()
    try:
        wait_for(lambda:server.health().state==State.HEALTHY)
        with socket.create_connection(server.camera_server.getsockname(),timeout=1) as wrong:
            wrong.sendall(CHANNEL.pack(b"IMG1",link.session^1))
            wait_for(lambda:"different controller session" in server.camera_error)
        assert server.health().state==State.HEALTHY and server.epoch==0
        assert server.frames.empty()
    finally:
        end.set()
        link.done.set()
        control.join(1)
        server.close()
