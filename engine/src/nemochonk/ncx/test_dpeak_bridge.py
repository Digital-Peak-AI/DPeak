"""Run with python test_dpeak_bridge.py path/to/tokenizer.json and adjacent engram-L1.json."""
import sys


if __name__ == "__main__":
    from dpeak_bridge import Bridge

    # nxtlvltech Native V3 run_engram_pytorch.py hash_window("Hello, world!")
    expected = (
        4547813, 23607763, 44251298, 49408528, 73176990, 91775238, 101075990, 121426042,
        128530695, 148206696, 173915758, 187923473, 198267656, 211454622, 231253503, 241334485,
        266829306, 280115398, 289180729, 318211246, 321748697, 351331736, 354384305, 376490189,
    )
    bridge = Bridge(sys.argv[1])
    bridge.feed(b"Hello,")
    assert bridge.feed(b" world!") == expected
    assert bridge.feed(b"") is None
    assert bridge.feed(b"\xe4") is None
    assert bridge.feed(b"\xb8") is None
    chinese = bridge.feed(b"\xad")
    bridge.reset()
    assert chinese is not None and bridge.feed(b"\xe4\xb8\xad") == chinese
    assert bridge.feed(b"\xed\xa0") is None
    assert bridge.feed(b"x" * 257) is None
    assert bridge.feed(b"Hello, world!") == expected

    control = Bridge(sys.argv[1], shuffled=True)
    shuffled = control.feed(b"Hello, world!")
    assert len(shuffled) == 24
    for row, ref, (_, start, p, _) in zip(shuffled, expected, bridge.heads):
        assert start <= row < start + p and (row - ref) % p == p // 2
    print("DPeak Layer 1 bridge OK")
