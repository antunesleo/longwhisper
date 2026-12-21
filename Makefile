SHELL := bash

.PHONY: build publish refuse-uncommitted-changes

build:
	rm -rf dist
	uv build

publish: refuse-uncommitted-changes build
	@if [ -z "$$UV_PUBLISH_TOKEN" ]; then \
		read -rsp "PyPI token (it is not shown while you paste): " UV_PUBLISH_TOKEN; echo; \
		export UV_PUBLISH_TOKEN; \
	fi; \
	uv publish

refuse-uncommitted-changes:
	@if [ -n "$$(git status --porcelain)" ]; then \
		echo "Commit your changes before publishing:"; git status --short; exit 1; \
	fi
