"""Run a registered agent on a separate JSettlers server using the native bridge."""

from .runner import register

if __name__ == "__main__":
    from catanatron.sota.jsettlers.cli import main

    register()
    main()
