"""Per-model scheduling: no source rewriting and no process-global monkey patch."""
import torch


class ParallelHeads:
    def __init__(self, model):
        self.model = model
        self.streams = [torch.cuda.Stream() for _ in range(3)]

    def __call__(self, hidden, pos):
        main = torch.cuda.current_stream()
        outputs = []
        for stream, name in zip(self.streams, ('point', 'conf', 'camera')):
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                value = getattr(self.model, name + '_decoder')(hidden, xpos=pos) \
                    if name != 'conf' or self.model.train_conf else None
                outputs.append(value)
        for stream in self.streams:
            main.wait_stream(stream)
        return tuple(outputs)
