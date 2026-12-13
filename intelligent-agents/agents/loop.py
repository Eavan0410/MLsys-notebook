from dataclasses import dataclass


@dataclass
class Pickup:
    location: str = "north"
    revision: int = 1

    def call(self, action, timeout=False):
        name, *args = action
        if timeout:
            return "timeout"
        if name == "read":
            return (self.location, self.revision)
        if name == "change":
            destination, observed = args
            if observed != self.revision:
                return "stale"
            self.location = destination
            self.revision += 1
            return "ok"
        raise ValueError(name)


def run(goal, feedback=True, faults=(), budget=4):
    """Read the current revision before retrying a write."""
    env = Pickup()
    trace, action = [], ("read",)
    for step in range(budget):
        reply = env.call(action, timeout=step in faults)
        trace.append((action, reply))
        if not feedback or reply == "ok":
            break
        if isinstance(reply, tuple):
            location, revision = reply
            if location == goal:
                break
            action = ("change", goal, revision)
        else:
            action = ("read",)
    return trace, env.location == goal


if __name__ == "__main__":
    for feedback in (False, True):
        print(run("south", feedback, faults=(1,)))
