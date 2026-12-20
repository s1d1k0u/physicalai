Slow processing on a file = slow motion. Slow processing on a live camera = stale frames (latency) from the driver buffer. Real-time systems should process the latest frame, not every frame.


OpenCV gives BGR. Models usually train on RGB. A mismatch causes no error, only silently worse accuracy. Always check the channel order a model expects.

