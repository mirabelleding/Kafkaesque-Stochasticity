class TemporalPointProcess:

    def __init__(
            self,
          #   occurrences: RecordsInput,
          #   exposure: RecordsInput | None = None,
          #   *,
          #   timestamp: str = "occurred_at",
          #   dimension: str | None = None,
          #   marks: tuple[str, ...] | None = None,
          #   periodicity: Periodicity | None = None,
          #   trend: Trend | None = None,
          #   excitation: Excitation | None = None,
          #   latent: Latent | None = None,
          #   batch: BatchArrival | None = None,
          #   changepoint:  None = None,
            ):
            ...


    def fit(self):
         ...

    def predict(self, start, end):
         ...

    def simulate(self, start, end):
         ...

    def summary(self):
         ...

    def plot(self):
         ...