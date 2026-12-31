# Test-only: Mooncake 0.3.13 dropped ReplicateConfig.with_soft_pin, which ModelExpress 0.9.0 still sets.
try:
    import mooncake.store as _store

    if not hasattr(_store.ReplicateConfig(), "with_soft_pin"):
        class ReplicateConfig(_store.ReplicateConfig):
            @property
            def with_soft_pin(self):
                return getattr(self, "_mx_soft_pin", False)

            @with_soft_pin.setter
            def with_soft_pin(self, value):
                self._mx_soft_pin = bool(value)

        _store.ReplicateConfig = ReplicateConfig
except Exception:
    pass
