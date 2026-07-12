"""Structured logging configuration with JSON output and trace ID propagation."""

import contextvars
import logging
import os

import structlog

session_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("session_id", default="")
turn_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("turn_id", default="")


def _add_service(service: str):
    def processor(_logger, _method_name, event_dict):
        event_dict["service"] = service
        return event_dict

    return processor


def _add_trace_ids(_logger, _method_name, event_dict):
    event_dict["session_id"] = session_id_var.get("")
    event_dict["turn_id"] = turn_id_var.get("")
    return event_dict


def configure_logging(service: str, level: str | None = None) -> None:
    if level is None:
        level = os.environ.get("LOG_LEVEL", "INFO")
    log_level = getattr(logging, level.upper(), logging.INFO)

    shared_processors = [
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _add_service(service),
        _add_trace_ids,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            *shared_processors,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)


def get_logger(name: str | None = None):
    return structlog.get_logger(name)


def set_trace_ids(session_id: str, turn_id: str) -> tuple[contextvars.Token, contextvars.Token]:
    return session_id_var.set(session_id), turn_id_var.set(turn_id)


def reset_trace_ids(tokens: tuple[contextvars.Token, contextvars.Token]) -> None:
    session_id_var.reset(tokens[0])
    turn_id_var.reset(tokens[1])
