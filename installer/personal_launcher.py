import multiprocessing

from research_agent.desktop_app import dispatch_frozen_parallel_worker, main


if __name__ == "__main__":
    if dispatch_frozen_parallel_worker():
        raise SystemExit(0)
    multiprocessing.freeze_support()
    raise SystemExit(main())
