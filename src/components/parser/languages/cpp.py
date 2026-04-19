from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.components.parser.base import ParserBase, ParserResult
from tree_sitter import Language, Parser
import tree_sitter_cpp as tscpp
from typing import List, Dict, Tuple, Optional
import re

from src.core.config import Settings


class CppParser(ParserBase):
    """
    C++ parser that mirrors the other language parsers:
    1) discover nodes and CONTAINS relations
    2) extract logic relations (USES/INHERITS) and unresolved links
    """

    BUILTIN_BLACKLIST = {
        "void",
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "std",
        "cout",
        "cin",
        "cerr",
        "clog",
        "printf",
        "scanf",
        "malloc",
        "free",
        "new",
        "delete",
        "size_t",
        "string",
        "vector",
        "map",
        "set",
        "unordered_map",
        "unordered_set",
        "shared_ptr",
        "unique_ptr",
        "make_shared",
        "make_unique",
    }

    HTTP_METHODS = ("get", "post", "put", "delete", "patch")

    def __init__(self, config: Settings):
        super().__init__(config)

    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        try:
            CPP_LANGUAGE = Language(tscpp.language())
            parser = Parser(CPP_LANGUAGE)
            bytes_content = content.encode("utf8")
            tree = parser.parse(bytes_content)

            def get_text(node):
                return bytes_content[node.start_byte:node.end_byte].decode("utf8")

            nodes: List[Node] = []
            relations: List[Relation] = []

            file_uri = self._make_stable_uri(file_path=file_path, kind="FILE", name=name)

            path_parts = file_path.split('/')
            for i in range(0, len(path_parts)):
                if i != len(path_parts) - 1:
                    dir_name = path_parts[i]
                    current_uri = self._make_stable_uri(
                        file_path='/'.join(path_parts[:i + 1]), kind="MODULE", name=dir_name
                    )
                    if not any(n.uri == current_uri for n in nodes):
                        nodes.append(
                            Node(
                                uri=current_uri,
                                repo_id=self.repo_id,
                                name=dir_name,
                                kind=NodeKind("MODULE"),
                                file_path='/'.join(path_parts[:i + 1]),
                            )
                        )
                else:
                    current_uri = file_uri

                if i > 0:
                    parent_dir_uri = self._make_stable_uri(
                        file_path='/'.join(path_parts[:i]), kind="MODULE", name=path_parts[i - 1]
                    )
                    relations.append(Relation(src=parent_dir_uri, dst=current_uri, type="CONTAINS"))

            local_scope: Dict[str, str] = {}

            file_signature_snippet = self._strip_cpp_implementations(content, keep_type_members=False)

            nodes.append(
                Node(
                    uri=file_uri,
                    repo_id=self.repo_id,
                    name=name,
                    kind=NodeKind("FILE"),
                    file_path=file_path,
                    language="cpp",
                    code_snippet=file_signature_snippet,
                    code_hash=self.compute_code_hash(file_signature_snippet),
                )
            )

            def discover_nodes(cursor, parent_uri: str, parent_name: str = ""):
                for child in cursor.children:
                    current_uri = parent_uri
                    current_name = parent_name
                    ntype = child.type

                    if ntype == "namespace_definition":
                        ns_name = self._extract_namespace_name(child, get_text)
                        if ns_name:
                            unique_name = f"{parent_name}.{ns_name}" if parent_name else ns_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind="MODULE", name=unique_name)
                            current_name = unique_name
                            nodes.append(
                                Node(
                                    uri=current_uri,
                                    repo_id=self.repo_id,
                                    name=ns_name,
                                    kind=NodeKind("MODULE"),
                                    file_path=file_path,
                                    language="cpp",
                                    code_snippet=get_text(child),
                                    code_hash=self.compute_code_hash(get_text(child)),
                                    metadata={
                                        "start_line": child.start_point[0] + 1,
                                        "end_line": child.end_point[0] + 1,
                                        "scope": unique_name,
                                    },
                                )
                            )
                            local_scope[unique_name] = current_uri
                            local_scope[ns_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))

                    elif ntype in ("class_specifier", "struct_specifier"):
                        class_name = self._extract_class_name(child, get_text)
                        if class_name:
                            unique_name = f"{parent_name}.{class_name}" if parent_name else class_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=unique_name)
                            current_name = unique_name
                            class_code = get_text(child)
                            class_signature_snippet = self._strip_cpp_implementations(class_code, keep_type_members=True)
                            nodes.append(
                                Node(
                                    uri=current_uri,
                                    repo_id=self.repo_id,
                                    name=class_name,
                                    kind=NodeKind("CLASS"),
                                    file_path=file_path,
                                    language="cpp",
                                    code_snippet=class_signature_snippet,
                                    code_hash=self.compute_code_hash(class_signature_snippet),
                                    metadata={
                                        "start_line": child.start_point[0] + 1,
                                        "end_line": child.end_point[0] + 1,
                                        "scope": unique_name,
                                    },
                                )
                            )
                            local_scope[unique_name] = current_uri
                            local_scope[class_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))

                    elif self._is_function_like_node(child):
                        fn_name = self._extract_function_name(child, get_text)
                        if fn_name:
                            is_ep, method, ep_url = self._check_is_endpoint(child, get_text)
                            kind = "ENDPOINT" if is_ep else "FUNCTION"
                            display_name = f"{fn_name} [{method.upper()}]" if is_ep else fn_name

                            unique_name = f"{parent_name}.{fn_name}" if parent_name else fn_name
                            unique_name = self._sanitize_symbol_name(unique_name)
                            current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)

                            metadata = {
                                "start_line": child.start_point[0] + 1,
                                "end_line": child.end_point[0] + 1,
                            }
                            params = self._extract_cpp_params(child, get_text)
                            if params:
                                metadata["parameters"] = params
                            if is_ep:
                                metadata["http_method"] = method.upper()
                                if ep_url:
                                    metadata["url"] = ep_url

                            snippet = get_text(child)
                            nodes.append(
                                Node(
                                    uri=current_uri,
                                    repo_id=self.repo_id,
                                    name=display_name,
                                    kind=NodeKind(kind),
                                    file_path=file_path,
                                    language="cpp",
                                    code_snippet=snippet,
                                    code_hash=self.compute_code_hash(snippet),
                                    metadata=metadata,
                                )
                            )
                            local_scope[unique_name] = current_uri
                            local_scope[fn_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))

                    discover_nodes(child, current_uri, current_name)

            discover_nodes(tree.root_node, file_uri, "")

            unclear_relations, extra_relations = self._extract_logic_relations(
                tree.root_node,
                file_uri,
                get_text,
                name,
                local_scope,
                file_path,
            )

            relations.extend(extra_relations)
            return ParserResult(nodes=nodes, relations=relations, unclear_relations=unclear_relations)

        except Exception as e:
            print(f"Error: {e}")
            return ParserResult(nodes=[], relations=[], unclear_relations=[])

    def _strip_cpp_implementations(self, source_code: str, keep_type_members: bool = True) -> str:
        """Strip C++ implementations while preserving signatures.

        - keep_type_members=True: preserve class/struct members; strip function bodies.
        - keep_type_members=False: collapse class/struct bodies for file-level snippets.
        """
        try:
            cpp_language = Language(tscpp.language())
            parser = Parser(cpp_language)
            source_bytes = source_code.encode("utf8")
            tree = parser.parse(source_bytes)

            replacements: List[Tuple[int, int, bytes]] = []
            stack = [tree.root_node]

            while stack:
                node = stack.pop()
                if not keep_type_members and node.type in ("class_specifier", "struct_specifier"):
                    body = node.child_by_field_name("body")
                    if body is None:
                        body = self._find_first_node_by_type(node, "field_declaration_list")
                    if body is not None:
                        replacements.append((body.start_byte, body.end_byte, b"{}"))
                        continue
                elif node.type == "function_definition":
                    body = node.child_by_field_name("body")
                    if body is not None:
                        replacements.append((body.start_byte, body.end_byte, b"{}"))
                        continue
                for child in node.children:
                    stack.append(child)

            if not replacements:
                return source_code

            replacements.sort(key=lambda item: item[0])

            parts: List[bytes] = []
            cursor = 0
            for start, end, replacement in replacements:
                parts.append(source_bytes[cursor:start])
                parts.append(replacement)
                cursor = end
            parts.append(source_bytes[cursor:])

            return b"".join(parts).decode("utf8")
        except Exception:
            return source_code

    def _extract_logic_relations(self, root_node, file_uri, get_text, file_name, scope, file_path):
        stack = [(root_node, file_uri)]
        unclear_relations: List[UnClearRelation] = []
        relations: List[Relation] = []

        include_aliases: Dict[str, Tuple[str, str]] = {}

        while stack:
            node, context_uri = stack.pop()
            ntype = node.type

            if ntype == "preproc_include":
                include_path = self._extract_include_path(get_text(node))
                if include_path:
                    node_names, dist = self._build_include_candidates(include_path)
                    for candidate in node_names:
                        unclear_relations.append(
                            UnClearRelation(src=context_uri, node_name=candidate, dist=dist, type="USES")
                        )
                        include_aliases[self._strip_extension(candidate)] = (candidate, dist)

            elif ntype in ("class_specifier", "struct_specifier"):
                class_name = self._extract_class_name(node, get_text)
                if class_name:
                    class_uri = scope.get(class_name, context_uri)
                    for base in self._extract_base_classes(node, get_text):
                        if base in scope:
                            relations.append(Relation(src=class_uri, dst=scope[base], type="INHERITS"))
                        else:
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            unclear_relations.append(
                                UnClearRelation(src=class_uri, node_name=base, dist=package, type="INHERITS")
                            )

            elif ntype == "call_expression":
                func_node = node.child_by_field_name("function")
                if func_node:
                    line_num = node.start_point[0] + 1
                    call_name = self._extract_call_name(get_text(func_node))
                    if call_name and call_name not in self.BUILTIN_BLACKLIST:
                        if call_name in scope:
                            relations.append(
                                Relation(
                                    src=context_uri,
                                    dst=scope[call_name],
                                    type="USES",
                                    props={"line_num": line_num},
                                )
                            )
                        elif call_name in include_aliases:
                            real_name, dist = include_aliases[call_name]
                            unclear_relations.append(
                                UnClearRelation(
                                    src=context_uri,
                                    node_name=real_name,
                                    dist=dist,
                                    type="USES",
                                    line_num=line_num,
                                )
                            )
                        else:
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            unclear_relations.append(
                                UnClearRelation(
                                    src=context_uri,
                                    node_name=call_name,
                                    dist=package,
                                    type="USES",
                                    line_num=line_num,
                                )
                            )

            if self._is_function_like_node(node):
                fn_name = self._extract_function_name(node, get_text)
                if fn_name:
                    fn_uri = scope.get(fn_name, context_uri)
                    for param in self._extract_cpp_params(node, get_text):
                        type_name = self._normalize_type_name(param.get("type", ""))
                        if not type_name or type_name in self.BUILTIN_BLACKLIST:
                            continue
                        if type_name in scope:
                            relations.append(Relation(src=fn_uri, dst=scope[type_name], type="USES"))
                        elif type_name in include_aliases:
                            real_name, dist = include_aliases[type_name]
                            unclear_relations.append(
                                UnClearRelation(src=fn_uri, node_name=real_name, dist=dist, type="USES")
                            )
                        else:
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            unclear_relations.append(
                                UnClearRelation(src=fn_uri, node_name=type_name, dist=package, type="USES")
                            )

            child_context = context_uri
            if ntype in ("class_specifier", "struct_specifier"):
                name = self._extract_class_name(node, get_text)
                if name and name in scope:
                    child_context = scope[name]
            elif ntype == "namespace_definition":
                name = self._extract_namespace_name(node, get_text)
                if name and name in scope:
                    child_context = scope[name]
            elif self._is_function_like_node(node):
                name = self._extract_function_name(node, get_text)
                if name and name in scope:
                    child_context = scope[name]

            for child in reversed(node.children):
                stack.append((child, child_context))

        return unclear_relations, relations

    def _sanitize_symbol_name(self, value: str) -> str:
        value = value.replace("::", ".")
        value = re.sub(r"\s+", "", value)
        value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
        value = value.strip("._")
        return value or "anonymous"

    def _strip_extension(self, name: str) -> str:
        if "." not in name:
            return name
        return name.rsplit('.', 1)[0]

    def _normalize_type_name(self, type_name: str) -> str:
        if not type_name:
            return ""
        type_name = type_name.strip()
        type_name = re.sub(r"\b(const|volatile|static|unsigned|signed)\b", "", type_name)
        type_name = re.sub(r"<.*>", "", type_name)
        type_name = type_name.replace("&", "").replace("*", "").strip()
        type_name = type_name.replace("::", ".")
        return self._sanitize_symbol_name(type_name)

    def _extract_include_path(self, include_text: str) -> str:
        # Handles #include "a/b.h" and #include <vector>
        match = re.search(r"#\s*include\s*[<\"]([^>\"]+)[>\"]", include_text)
        return match.group(1).strip() if match else ""

    def _build_include_candidates(self, include_path: str) -> Tuple[List[str], str]:
        normalized = include_path.replace('\\', '/').strip()
        parts = [p for p in normalized.split('/') if p and p != '.']
        if not parts:
            return [], ""

        file_name = parts[-1]
        dist = '/'.join(parts[:-1]).replace('/', '.') if len(parts) > 1 else ""

        candidates = [file_name]
        if '.' not in file_name:
            candidates.extend([f"{file_name}.h", f"{file_name}.hpp", f"{file_name}.cpp", f"{file_name}.cc", f"{file_name}.cxx"])

        return candidates, dist

    def _extract_namespace_name(self, node, get_text_fn) -> str:
        name_node = node.child_by_field_name("name")
        if name_node:
            return self._sanitize_symbol_name(get_text_fn(name_node))

        text = get_text_fn(node)
        match = re.search(r"\bnamespace\s+([A-Za-z_][A-Za-z0-9_:]*)", text)
        if match:
            return self._sanitize_symbol_name(match.group(1))
        # anonymous namespace fallback
        return f"anonymous_ns_{node.start_point[0] + 1}"

    def _extract_class_name(self, node, get_text_fn) -> str:
        name_node = node.child_by_field_name("name")
        if name_node:
            return self._sanitize_symbol_name(get_text_fn(name_node))

        text = get_text_fn(node)
        match = re.search(r"\b(class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)", text)
        if match:
            return self._sanitize_symbol_name(match.group(2))
        return ""

    def _is_function_like_node(self, node) -> bool:
        if node.type == "function_definition":
            return True
        if node.type in ("declaration", "field_declaration"):
            return self._find_first_node_by_type(node, "function_declarator") is not None
        return False

    def _extract_function_name(self, node, get_text_fn) -> str:
        # Prefer declarator tree if available.
        declarator = node.child_by_field_name("declarator")
        if not declarator:
            declarator = self._find_first_node_by_type(node, "function_declarator")

        if declarator:
            ident = self._extract_identifier_from_declarator(declarator, get_text_fn)
            if ident:
                return self._sanitize_symbol_name(ident)

        text = get_text_fn(node)
        # fallback: return function token before "(".
        match = re.search(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*\(", text)
        if match:
            return self._sanitize_symbol_name(match.group(1))
        return ""

    def _extract_identifier_from_declarator(self, node, get_text_fn) -> str:
        if node.type in ("identifier", "field_identifier", "qualified_identifier", "destructor_name", "operator_name"):
            return get_text_fn(node)

        name_node = node.child_by_field_name("declarator")
        if name_node:
            name = self._extract_identifier_from_declarator(name_node, get_text_fn)
            if name:
                return name

        for child in node.children:
            name = self._extract_identifier_from_declarator(child, get_text_fn)
            if name:
                return name

        return ""

    def _extract_cpp_params(self, node, get_text_fn) -> list:
        params = []
        declarator = node.child_by_field_name("declarator")
        if not declarator:
            declarator = self._find_first_node_by_type(node, "function_declarator")

        if not declarator:
            return params

        params_node = declarator.child_by_field_name("parameters")
        if not params_node:
            for child in declarator.children:
                if child.type == "parameter_list":
                    params_node = child
                    break

        if not params_node:
            return params

        for child in params_node.children:
            if child.type != "parameter_declaration":
                continue

            type_node = child.child_by_field_name("type")
            decl_node = child.child_by_field_name("declarator")
            name = ""
            if decl_node:
                name = self._sanitize_symbol_name(self._extract_identifier_from_declarator(decl_node, get_text_fn))

            type_name = ""
            if type_node:
                type_name = self._normalize_type_name(get_text_fn(type_node))

            entry = {}
            if name:
                entry["name"] = name
            if type_name:
                entry["type"] = type_name
            if entry:
                params.append(entry)

        return params

    def _find_first_node_by_type(self, node, type_name: str):
        if node.type == type_name:
            return node
        for child in node.children:
            found = self._find_first_node_by_type(child, type_name)
            if found:
                return found
        return None

    def _extract_base_classes(self, class_node, get_text_fn) -> List[str]:
        text = get_text_fn(class_node)
        # Capture the inheritance segment between ':' and '{'.
        match = re.search(r":([^\{]+)\{", text, re.DOTALL)
        if not match:
            return []

        raw = match.group(1)
        bases: List[str] = []
        for part in raw.split(','):
            candidate = part.strip()
            candidate = re.sub(r"\b(public|private|protected|virtual)\b", "", candidate).strip()
            candidate = re.sub(r"<.*>", "", candidate).strip()
            candidate = self._sanitize_symbol_name(candidate)
            if candidate:
                bases.append(candidate)

        return bases

    def _extract_call_name(self, call_text: str) -> str:
        # Handles names like foo, ns::foo, obj.method, ptr->method
        call_text = call_text.strip()
        if "->" in call_text:
            call_text = call_text.split("->")[-1]
        if "." in call_text:
            call_text = call_text.split('.')[-1]
        if "::" in call_text:
            call_text = call_text.split("::")[-1]

        match = re.search(r"([A-Za-z_~][A-Za-z0-9_]*)$", call_text)
        if not match:
            return ""
        return self._sanitize_symbol_name(match.group(1))

    def _check_is_endpoint(self, node, get_text_fn):
        """
        Generic C++ endpoint heuristic:
        - looks for .get/.post/.put/.delete/.patch style route registration
        - extracts first path-like string argument when present
        """
        text = get_text_fn(node)

        method_match = re.search(r"(?:\.|->)(get|post|put|delete|patch)\s*\(", text, re.IGNORECASE)
        if method_match:
            method = method_match.group(1).lower()
            path_match = re.search(r"\(\s*['\"]([^'\"]+)['\"]", text)
            url = path_match.group(1) if path_match else None
            return True, method, url

        # Support simple macro-like route forms such as ROUTE("/path", ...)
        generic_route_match = re.search(r"\b(route|endpoint)\b\s*\(\s*['\"]([^'\"]+)['\"]", text, re.IGNORECASE)
        if generic_route_match:
            return True, "get", generic_route_match.group(2)

        return False, "", None
