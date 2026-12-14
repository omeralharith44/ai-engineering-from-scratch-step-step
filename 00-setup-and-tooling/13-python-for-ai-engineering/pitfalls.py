"""Isolate two bugs in local objects, then verify independent state."""


def demonstrate() -> tuple[list[list[int]], list[list[int]], list[int], list[int]]:
    shared = [[0, 0]] * 2
    separate = [[0, 0] for _ in range(2)]
    shared[0][0] = separate[0][0] = 1

    # Intentionally broken. Defining this locally confines sharing to one demo.
    def bad(value: int, history: list[int] = []) -> list[int]:
        history.append(value)
        return history

    def good(value: int, history: list[int] | None = None) -> list[int]:
        if history is None:
            history = []
        history.append(value)
        return history

    bad(6)
    good(6)
    return shared, separate, bad(4), good(4)


if __name__ == "__main__":
    shared, separate, bad, good = demonstrate()
    print("Shared rows:", shared, "| Independent rows:", separate)
    print("Shared default:", bad, "| Fresh default:", good)
