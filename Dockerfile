FROM python:3.12-slim

WORKDIR /submission

COPY requirements.txt /submission/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /submission/requirements.txt

COPY agent.py pin_repair.py hybrid_router.py local_detector.py coordinates.py \
     result_format.py vision.py symbol_review.py symbol_geometry.py \
     overlap_geometry.py tile_model.py tile_prompt.txt ic_library.json \
     semantics.py palette.py run.sh /submission/
RUN chmod +x /submission/run.sh

COPY models /submission/models

ENV LLM_ENABLE_THINKING="0"
ENV LLM_WORKERS="6"
ENV LLM_TIMEOUT_SECONDS="180"
ENV LLM_MAX_TOKENS="16384"
ENV LLM_SINGLE_VIEW=0
ENV LLM_REVIEW_MAX_SIDE=800
ENV HYBRID_REVIEW_ROUTER="enabled"
ENV LOCAL_DETECTOR_WEIGHTS="/submission/models/detector.onnx"
ENV LLM_COMPACT_AUDIT="1"
ENV LLM_AUDIT_REUSE_PINS="1"

ENTRYPOINT ["/submission/run.sh"]
