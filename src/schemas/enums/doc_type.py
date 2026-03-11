from enum import Enum


class DocumentationType(Enum):
    README = 0
    API_REFERENCE = 1
    ARCHITECTURE = 2
    GETTING_STARTED = 3
    CONTRIBUTING_GUIDE = 4
    CODE_OF_CONDUCT = 5
    CHANGELOG = 6
    DEPLOYMENT_GUIDE = 7
    TROUBLESHOOTING = 8
    FAQ = 9


class OutputFormat(Enum):
    MARKDOWN = 0
    ASCIIDOC = 1
    RESTRUCTURED_TEXT = 2
    HTML = 3
    PDF = 4