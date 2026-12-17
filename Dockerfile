# Image for the container runs in the README and for the Linux test run.
#
#   docker build -t whykilled-dev --target runtime .   # whykilled plus the examples
#   docker build -t whykilled-test --target test .     # the same, with pytest and the tests
#
# Another Python version: add --build-arg PYTHON=3.10
ARG PYTHON=3.12
FROM python:${PYTHON}-slim AS runtime
COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install --no-cache-dir --root-user-action=ignore /src
COPY examples /examples
WORKDIR /examples

FROM runtime AS test
RUN pip install --no-cache-dir --root-user-action=ignore "pytest>=8"
COPY tests /src/tests
COPY examples /src/examples
WORKDIR /src
CMD ["python", "-m", "pytest", "-q"]
