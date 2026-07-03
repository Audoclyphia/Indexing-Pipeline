from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.components.parser.base import ParserBase, ParserResult
import re
from tree_sitter import Language, Parser
import tree_sitter_javascript as tsjavascript
from typing import List, Dict, Tuple, Optional
from src.core.config import Settings


class JavaScriptParser(ParserBase):
    
    # Filter out common built-ins to keep the KG focused on project logic
    BUILTIN_BLACKLIST = {
        'console', 'log', 'warn', 'error', 'info', 'debug',
        'JSON', 'parse', 'stringify', 'Math', 'Date', 'Array', 'Object',
        'String', 'Number', 'Boolean', 'Symbol', 'Map', 'Set', 'WeakMap', 'WeakSet',
        'Promise', 'setTimeout', 'setInterval', 'clearTimeout', 'clearInterval',
        'parseInt', 'parseFloat', 'isNaN', 'isFinite', 'encodeURI', 'decodeURI',
        'encodeURIComponent', 'decodeURIComponent', 'require', 'module', 'exports',
        'process', 'Buffer', '__dirname', '__filename', 'global',
        'undefined', 'null', 'NaN', 'Infinity', 'eval', 'Function',
        'Error', 'TypeError', 'ReferenceError', 'SyntaxError', 'RangeError',
        'document', 'window', 'navigator', 'location', 'history', 'localStorage',
        'sessionStorage', 'fetch', 'XMLHttpRequest', 'alert', 'confirm', 'prompt',
        'then', 'catch', 'finally', 'async', 'await', 'push', 'pop', 'shift',
        'unshift', 'slice', 'splice', 'map', 'filter', 'reduce', 'forEach', 'find',
        'findIndex', 'some', 'every', 'includes', 'indexOf', 'join', 'split',
        'trim', 'toLowerCase', 'toUpperCase', 'replace', 'match', 'test',
        'keys', 'values', 'entries', 'assign', 'freeze', 'seal',
        'hasOwnProperty', 'toString', 'valueOf', 'length', 'prototype'
    }
    
    def __init__(self, config: Settings):
        super().__init__(config)

    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        try:
            JS_LANGUAGE = Language(tsjavascript.language())
            parser = Parser(JS_LANGUAGE)
            bytes_content = content.encode("utf8")
            tree = parser.parse(bytes_content)

            def get_text(node):
                return bytes_content[node.start_byte:node.end_byte].decode("utf8")

            def _safe_name(name: str) -> str:
                return re.sub(r'[^a-zA-Z0-9_.$]+', '_', name).strip('_') or "anonymous"

            def _extract_callable_name(node) -> Tuple[Optional[str], str]:
                """Return (name, source) for function-like nodes."""
                # Function declarations/methods and some function expressions expose name as a field.
                name_node = node.child_by_field_name("name")
                if name_node:
                    return get_text(name_node), "name_field"

                # In some grammars, function_expression keeps the identifier as direct child.
                if node.type == "function_expression":
                    for subchild in node.children:
                        if subchild.type == "identifier":
                            return get_text(subchild), "identifier_child"

                return None, ""

            def _infer_anonymous_name(node) -> Tuple[str, str]:
                """Infer a stable, meaningful label for anonymous callables from surrounding syntax."""
                parent = node.parent
                if parent:
                    # const handler = () => {}
                    if parent.type == "variable_declarator":
                        name_node = parent.child_by_field_name("name")
                        if name_node:
                            return _safe_name(get_text(name_node)), "variable_declarator"

                    # this.handler = function() {} / obj.fn = () => {}
                    if parent.type == "assignment_expression":
                        left_node = parent.child_by_field_name("left")
                        if left_node:
                            return _safe_name(get_text(left_node)), "assignment_expression"

                    # { transform: () => {} }
                    if parent.type in ("pair", "pair_pattern"):
                        key_node = parent.child_by_field_name("key")
                        if key_node:
                            return _safe_name(get_text(key_node)), "object_property"

                    # app.use((req, res) => {})
                    if parent.type == "arguments":
                        call_node = parent.parent
                        if call_node and call_node.type == "call_expression":
                            callee = call_node.child_by_field_name("function")
                            if callee:
                                arg_nodes = list(parent.named_children)
                                try:
                                    arg_index = arg_nodes.index(node)
                                except ValueError:
                                    arg_index = 0
                                callee_name = _safe_name(get_text(callee))

                                # Include route/path hint when first arg is a string to reduce collisions
                                # across many route handlers such as server.post('/x', ...).
                                route_hint = ""
                                if arg_nodes:
                                    first_arg = arg_nodes[0]
                                    if first_arg.type in ("string", "template_string"):
                                        route_hint_raw = get_text(first_arg).strip("'\"`")
                                        if route_hint_raw:
                                            route_hint = f"_{_safe_name(route_hint_raw)}"

                                line_no = node.start_point[0] + 1
                                return (
                                    f"callback_{callee_name}{route_hint}_arg{arg_index}_line{line_no}",
                                    "call_argument",
                                )

                line_no = node.start_point[0] + 1
                return f"anonymous_line_{line_no}_{node.start_byte}", "location_fallback"

            def _extract_node_snippet(node) -> str:
                """Best-effort source snippet extraction for callable nodes."""
                snippet = get_text(node)
                if snippet and snippet.strip():
                    return snippet

                # Rare fallback: include parent expression/declaration if callable slice is empty.
                parent = node.parent
                if parent:
                    parent_snippet = get_text(parent)
                    if parent_snippet and parent_snippet.strip():
                        return parent_snippet

                return ""

            nodes: List[Node] = []
            relations: List[Relation] = []
            
            # --- map variable/field name to type name ---
            var_types: Dict[str, str] = {}
            
            # Create Root File Node
            file_uri = self._make_stable_uri(file_path=file_path, kind="FILE", name=name)
            
            path_parts = file_path.split('/')
            
            for i in range(0, len(path_parts)):
                if (i != len(path_parts) - 1):
                    dir_name = path_parts[i]
                    current_uri = self._make_stable_uri(file_path='/'.join(path_parts[:i+1]), kind="MODULE", name=dir_name)
                    
                    if not any(n.uri == current_uri for n in nodes):
                        nodes.append(Node(
                            uri=current_uri, repo_id=self.repo_id, name=dir_name, kind=NodeKind("MODULE"),
                            file_path='/'.join(path_parts[:i+1])
                        ))
                else:
                    current_uri = file_uri
                    
                if i > 0:
                    parent_dir_uri = self._make_stable_uri(file_path='/'.join(path_parts[:i]), kind="MODULE", name=path_parts[i-1])
                    relations.append(Relation(src=parent_dir_uri, dst=current_uri, type="CONTAINS"))
                
            # Map names to URIs within this file scope for local resolution
            local_scope: Dict[str, str] = {}

            file_signature_snippet = self._strip_javascript_implementations(content, keep_type_members=False)

            nodes.append(Node(
                uri=file_uri, repo_id=self.repo_id, name=name, kind=NodeKind("FILE"),
                file_path=file_path, language="javascript", code_snippet=file_signature_snippet,
                code_hash=self.compute_code_hash(file_signature_snippet)
            ))

            # --- Pass 1: Node Discovery & Structural Hierarchy ---
            # This pass builds the "CONTAINS" tree and collects variable/field types
            def discover_nodes(cursor, parent_uri, parent_name=""):
                for child in cursor.children:
                    current_uri = parent_uri
                    current_name = parent_name
                    
                    # Handle class declarations
                    if child.type == "class_declaration":
                        c_name_node = child.child_by_field_name("name")
                        if c_name_node:
                            c_name = get_text(c_name_node)
                            current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=c_name)
                            current_name = c_name
                            class_code = get_text(child)
                            class_signature_snippet = self._strip_javascript_implementations(class_code, keep_type_members=True)
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("CLASS"),
                                file_path=file_path, language="javascript", code_snippet=class_signature_snippet,
                                code_hash=self.compute_code_hash(class_signature_snippet),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[c_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle class expressions (const MyClass = class { ... })
                    elif child.type == "class":
                        c_name_node = child.child_by_field_name("name")
                        if c_name_node:
                            c_name = get_text(c_name_node)
                            current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=c_name)
                            current_name = c_name
                            class_expr_code = get_text(child)
                            class_expr_signature_snippet = self._strip_javascript_implementations(class_expr_code, keep_type_members=True)
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("CLASS"),
                                file_path=file_path, language="javascript", code_snippet=class_expr_signature_snippet,
                                code_hash=self.compute_code_hash(class_expr_signature_snippet),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[c_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                        
                    # Handle function declarations
                    elif child.type == "function_declaration":
                        if not self._has_javascript_implementation(child):
                            continue

                        f_name_node = child.child_by_field_name("name")
                        if f_name_node:
                            f_name = get_text(f_name_node)
                            is_ep, method, ep_url = self._check_is_endpoint(child, get_text)
                            
                            kind = "ENDPOINT" if is_ep else "FUNCTION"
                            disp_name = f"{f_name} [{method.upper()}]" if is_ep else f_name
                            
                            # Include parent class name to make URI unique
                            unique_name = f"{parent_name}.{f_name}" if parent_name else f_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                            metadata = {"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            if is_ep:
                                metadata["http_method"] = method.upper()
                                metadata["url"] = ep_url if ep_url else "/"
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                                file_path=file_path, language="javascript", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata=metadata
                            ))
                            local_scope[f_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle function expressions/arrow functions (including anonymous callbacks)
                    elif child.type in ("function", "function_expression", "arrow_function"):
                        if not self._has_javascript_implementation(child):
                            continue

                        explicit_name, name_source = _extract_callable_name(child)
                        inferred_name_source = ""
                        if explicit_name:
                            f_name = explicit_name
                        else:
                            f_name, inferred_name_source = _infer_anonymous_name(child)
                        is_anonymous = explicit_name is None
                        
                        is_ep, method, ep_url = self._check_is_endpoint(child, get_text)
                        if self._should_skip_small_callable(child, explicit_name, is_ep):
                            continue
                        
                        kind = "ENDPOINT" if is_ep else "FUNCTION"
                        disp_name = f"{f_name} [{method.upper()}]" if is_ep else f_name
                        
                        unique_name = f"{parent_name}.{f_name}" if parent_name else f_name
                        snippet = _extract_node_snippet(child)
                        current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                        nodes.append(Node(
                            uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                            file_path=file_path, language="javascript", code_snippet=snippet,
                            code_hash=self.compute_code_hash(snippet) if snippet else None,
                            metadata={
                                "start_line": child.start_point[0] + 1,
                                "end_line": child.end_point[0] + 1,
                                "is_anonymous": is_anonymous,
                                "callable_syntax": child.type,
                                "name_source": name_source if explicit_name else inferred_name_source,
                                "http_method": method.upper() if is_ep else "",
                                "url": (ep_url if ep_url else "/") if is_ep else "",
                            }
                        ))
                        # Keep local scope for explicitly named functions only.
                        if explicit_name:
                            local_scope[f_name] = current_uri
                        relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle method definitions in classes
                    elif child.type == "method_definition":
                        if not self._has_javascript_implementation(child):
                            continue

                        m_name_node = child.child_by_field_name("name")
                        if m_name_node:
                            m_name = get_text(m_name_node)
                            is_ep, method, ep_url = self._check_is_endpoint(child, get_text)
                            
                            kind = "ENDPOINT" if is_ep else "FUNCTION"
                            disp_name = f"{m_name} [{method.upper()}]" if is_ep else m_name
                            
                            # Include parent class name to make URI unique
                            unique_name = f"{parent_name}.{m_name}" if parent_name else m_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind=kind, name=unique_name)
                            metadata = {"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            if is_ep:
                                metadata["http_method"] = method.upper()
                                metadata["url"] = ep_url if ep_url else "/"
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                                file_path=file_path, language="javascript", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata=metadata
                            ))
                            local_scope[m_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # --- Handle field definitions (class fields) ---
                    elif child.type == "field_definition":
                        # Class field: e.g., jwtService = new JwtService()
                        name_node = child.child_by_field_name("name")
                        value_node = child.child_by_field_name("value")
                        if name_node and value_node:
                            field_name = get_text(name_node)
                            # Check if the value is a new expression
                            if value_node.type == "new_expression":
                                constructor = value_node.child_by_field_name("constructor")
                                if constructor:
                                    type_name = get_text(constructor).split('(')[0].strip()
                                    var_types[field_name] = type_name
                            # Also handle simple assignments like this.jwtService = jwtService
                            # (could be extended, but for now focus on new expressions)
                    
                    # --- Handle variable declarators with new expressions ---
                    elif child.type in ("lexical_declaration", "variable_declaration"):
                        for declarator in child.children:
                            if declarator.type == "variable_declarator":
                                name_node = declarator.child_by_field_name("name")
                                value_node = declarator.child_by_field_name("value")
                                if name_node and value_node:
                                    var_name = get_text(name_node)
                                    # Check if value is a new expression
                                    if value_node.type == "new_expression":
                                        constructor = value_node.child_by_field_name("constructor")
                                        if constructor:
                                            type_name = get_text(constructor).split('(')[0].strip()
                                            var_types[var_name] = type_name
                                    # Also handle simple assignments where value is an identifier (imported class)
                                    # e.g., const jwtService = JwtService; (but JwtService would be a class reference)
                                    # For now, we only capture new expressions; can be extended.

                    discover_nodes(child, current_uri, current_name)

            discover_nodes(tree.root_node, file_uri, "")

            # --- Pass 2: Logic & Dependency Extraction ---
            unclear_relations, extra_relations, extra_nodes = self._extract_logic_relations(
                tree.root_node, file_uri, get_text, name, local_scope, var_types, file_path
            )
            
            relations.extend(extra_relations)
            nodes.extend(extra_nodes)
            
            return ParserResult(nodes=nodes, relations=relations, unclear_relations=unclear_relations)

        except Exception as e:
            print(f"Error: {e}")
            # In production, you might want to log and re-raise or return empty result
            return ParserResult(nodes=[], relations=[], unclear_relations=[])

    def _strip_javascript_implementations(self, source_code: str, keep_type_members: bool = True) -> str:
        """Strip JavaScript implementations while preserving signatures.

        - keep_type_members=True: preserve class members; strip callable bodies.
        - keep_type_members=False: collapse class bodies for file-level snippets.
        """
        try:
            js_language = Language(tsjavascript.language())
            parser = Parser(js_language)
            source_bytes = source_code.encode("utf8")
            tree = parser.parse(source_bytes)

            replacements: List[Tuple[int, int, bytes]] = []
            stack = [tree.root_node]

            while stack:
                node = stack.pop()
                if not keep_type_members and node.type in ("class_declaration", "class"):
                    body = node.child_by_field_name("body")
                    if body is None:
                        for child in node.children:
                            if child.type == "class_body":
                                body = child
                                break
                    if body is not None:
                        replacements.append((body.start_byte, body.end_byte, b"{}"))
                        continue
                elif node.type in (
                    "function_declaration",
                    "function",
                    "function_expression",
                    "arrow_function",
                    "method_definition",
                ):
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

    def _extract_logic_relations(self, root_node, file_uri, get_text, file_name, scope, var_types, file_path):
        stack = [(root_node, file_uri)]
        realname_import = {}  # alias -> (real_name, module_dist)
        relation_mapping = []
        relations = []
        nodes = []  # Extra nodes discovered during relation extraction (e.g., endpoints)

        def _normalize_module_path(module_path: str) -> str:
            return (module_path or "").strip().strip("'\"").replace("\\", "/")

        def _emit_module_file_unclear_relation(src_uri: str, module_path: str) -> None:
            """Emit unclear USES relation pointing to imported module FILE node(s)."""
            normalized = _normalize_module_path(module_path)
            if not normalized:
                return

            # Ignore package imports (e.g., express, next) and focus on local/module paths.
            if not (normalized.startswith("./") or normalized.startswith("../") or normalized.startswith("/")):
                return

            parts = [p for p in normalized.split("/") if p and p != "."]
            if not parts:
                return

            module_name = parts[-1]
            parent_dist = '/'.join(parts[:-1])
            dist = parent_dist.replace('/', '.') if parent_dist else ""

            # Candidate names to match FILE nodes generated from extensionless imports.
            name_candidates = [module_name]
            if '.' not in module_name:
                name_candidates.append(f"{module_name}.js")
            elif module_name.endswith('.mjs') or module_name.endswith('.cjs'):
                # Common file-node naming can still be .js in repositories.
                base = module_name.rsplit('.', 1)[0]
                name_candidates.append(f"{base}.js")

            for candidate in name_candidates:
                relation_mapping.append(
                    UnClearRelation(src=src_uri, node_name=candidate, dist=dist, type="USES")
                )

        while stack:
            node, context_uri = stack.pop()

            # 1. Inheritance (extends)
            if node.type in ("class_declaration", "class"):
                class_name_node = node.child_by_field_name("name")
                if class_name_node:
                    class_name = get_text(class_name_node)
                    context_uri = scope.get(class_name, context_uri)
                    
                    # Look for extends clause in class body
                    base_name = None
                    for child in node.children:
                        if child.type == "class_heritage":
                            # class_heritage contains the extends clause
                            for heritage_child in child.children:
                                if heritage_child.type == "identifier":
                                    base_name = get_text(heritage_child)
                                    break
                                elif heritage_child.type == "member_expression":
                                    base_name = get_text(heritage_child)
                                    break
                            break
                    
                    if base_name:
                        # Resolve the base_name
                        if base_name in realname_import:
                            real_name, dist = realname_import[base_name]
                            relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="INHERITS")
                            )
                        elif base_name in scope:
                            relations.append(Relation(src=context_uri, dst=scope.get(base_name), type="INHERITS"))
                        else:
                            # Not imported and not in scope - assume same package
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            relation_mapping.append(
                                UnClearRelation(src=context_uri, node_name=base_name, dist=package, type="INHERITS")
                            )

            # 2. ES6 Imports
            elif node.type == "import_statement":
                source_node = node.child_by_field_name("source")
                module_path = ""
                if source_node:
                    module_path = get_text(source_node).strip("'\"")

                # Link current file/scope to imported module FILE node even if symbols are never used.
                _emit_module_file_unclear_relation(context_uri, module_path)
                
                # Handle different import styles
                for child in node.children:
                    # import { a, b } from 'module'
                    if child.type == "import_clause":
                        for import_child in child.children:
                            # Default import: import Foo from 'module'
                            if import_child.type == "identifier":
                                name = get_text(import_child)
                                realname_import[name] = (name, module_path)
                            
                            # Named imports: import { Foo, Bar as Baz } from 'module'
                            elif import_child.type == "named_imports":
                                for spec in import_child.children:
                                    if spec.type == "import_specifier":
                                        name_node = spec.child_by_field_name("name")
                                        alias_node = spec.child_by_field_name("alias")
                                        if name_node:
                                            real_name = get_text(name_node)
                                            alias = get_text(alias_node) if alias_node else real_name
                                            realname_import[alias] = (real_name, module_path)
                            
                            # Namespace import: import * as Foo from 'module'
                            elif import_child.type == "namespace_import":
                                for ns_child in import_child.children:
                                    if ns_child.type == "identifier":
                                        name = get_text(ns_child)
                                        realname_import[name] = (name, module_path)

            # 3. CommonJS require
            elif node.type == "variable_declarator":
                name_node = node.child_by_field_name("name")
                value_node = node.child_by_field_name("value")
                
                if name_node and value_node and value_node.type == "call_expression":
                    func_node = value_node.child_by_field_name("function")
                    if func_node and get_text(func_node) == "require":
                        args = value_node.child_by_field_name("arguments")
                        if args:
                            for arg in args.children:
                                if arg.type == "string":
                                    module_path = get_text(arg).strip("'\"")

                                    # Link current file/scope to required module FILE node.
                                    _emit_module_file_unclear_relation(context_uri, module_path)
                                    
                                    # Handle destructuring: const { a, b } = require('module')
                                    if name_node.type == "object_pattern":
                                        for prop in name_node.children:
                                            if prop.type == "shorthand_property_identifier_pattern":
                                                prop_name = get_text(prop)
                                                realname_import[prop_name] = (prop_name, module_path)
                                            elif prop.type == "pair_pattern":
                                                key = prop.child_by_field_name("key")
                                                value = prop.child_by_field_name("value")
                                                if key and value:
                                                    real_name = get_text(key)
                                                    alias = get_text(value)
                                                    realname_import[alias] = (real_name, module_path)
                                    else:
                                        name = get_text(name_node)
                                        realname_import[name] = (name, module_path)

            # 4. Function/Method Calls (enhanced to handle member expressions)
            elif node.type == "call_expression":
                func_node = node.child_by_field_name("function")
                if func_node:
                    line_num = node.start_point[0] + 1
                    
                    # SPECIAL CASE: Detect route registrations (router.get/post/etc)
                    # This handles cases like: router.post("/signup", signup)
                    if func_node.type == "member_expression":
                        prop_node = func_node.child_by_field_name("property")
                        if prop_node:
                            method_name = get_text(prop_node).lower()
                            # Check if this is a route registration method
                            if method_name in ['get', 'post', 'put', 'delete', 'patch', 'all', 'use']:
                                # Extract the endpoint path from first argument
                                endpoint_path = self._extract_endpoint_path(node, get_text)
                                
                                # Extract handler info from arguments
                                args = node.child_by_field_name("arguments")
                                handler_name = None
                                handler_is_inline = False
                                
                                if args:
                                    arg_list = list(args.named_children)
                                    # Handler is typically the last argument (after middleware)
                                    for arg in arg_list:
                                        if arg.type == "identifier":
                                            handler_name = get_text(arg)
                                        elif arg.type == "member_expression":
                                            # Handle cases like ctrl.getItems
                                            handler_name = get_text(arg)
                                        elif arg.type in ("function", "function_expression", "arrow_function"):
                                            # Inline handler - will be processed by discover_nodes, don't duplicate
                                            handler_is_inline = True
                                
                                # Only create endpoint node for named handler references (not inline functions)
                                # Inline function endpoints are already handled by discover_nodes pass
                                # Skip router.use() as they typically mount sub-routers or middleware
                                if endpoint_path and endpoint_path not in ['', '/'] and not handler_is_inline and handler_name and method_name != 'use':
                                    # Generate a meaningful endpoint name using re.sub (same as _safe_name)
                                    route_safe_name = re.sub(r'[^a-zA-Z0-9_.$]+', '_', endpoint_path).strip('_') or "root"
                                    endpoint_name = f"{handler_name}_{method_name}_{route_safe_name}"
                                    
                                    endpoint_uri = self._make_stable_uri(
                                        file_path=file_path, 
                                        kind="ENDPOINT", 
                                        name=endpoint_name
                                    )
                                    
                                    # Create display name with HTTP method
                                    display_name = f"{endpoint_path} [{method_name.upper()}]"
                                    
                                    # Create endpoint node
                                    endpoint_metadata = {
                                        "start_line": line_num,
                                        "end_line": line_num,
                                        "http_method": method_name.upper(),
                                        "url": endpoint_path,
                                        "route_registration": True
                                    }
                                    
                                    nodes.append(Node(
                                        uri=endpoint_uri,
                                        repo_id=self.repo_id,
                                        name=display_name,
                                        kind=NodeKind("ENDPOINT"),
                                        file_path=file_path,
                                        language="javascript",
                                        code_snippet=get_text(node),
                                        code_hash=self.compute_code_hash(get_text(node)),
                                        metadata=endpoint_metadata
                                    ))
                                    
                                    # Link endpoint to containing file
                                    relations.append(Relation(
                                        src=context_uri, 
                                        dst=endpoint_uri, 
                                        type="CONTAINS"
                                    ))
                                    
                                    # Try to link endpoint to handler function
                                    if handler_name and handler_name not in self.BUILTIN_BLACKLIST:
                                        if handler_name in scope:
                                            # Handler is defined in this file
                                            relations.append(Relation(
                                                src=endpoint_uri,
                                                dst=scope[handler_name],
                                                type="USES",
                                                props={"line_num": line_num}
                                            ))
                                        elif handler_name in realname_import:
                                            # Handler is imported from another module
                                            real_name, dist = realname_import[handler_name]
                                            relation_mapping.append(
                                                UnClearRelation(
                                                    src=endpoint_uri,
                                                    node_name=real_name,
                                                    dist=dist,
                                                    type="USES",
                                                    line_num=line_num
                                                )
                                            )
                    
                    # Case 1: Simple identifier (function call)
                    if func_node.type == "identifier":
                        call_name = get_text(func_node)
                        if call_name not in self.BUILTIN_BLACKLIST:
                            if call_name in realname_import:
                                real_name, dist = realname_import[call_name]
                                relation_mapping.append(
                                    UnClearRelation(
                                        src=context_uri,
                                        node_name=real_name,
                                        dist=dist,
                                        type="USES",
                                        line_num=line_num,
                                    )
                                )
                            elif call_name in scope:
                                relations.append(
                                    Relation(
                                        src=context_uri,
                                        dst=scope.get(call_name),
                                        type="USES",
                                        props={"line_num": line_num},
                                    )
                                )
                    
                    # Case 2: Member expression (obj.method())
                    elif func_node.type == "member_expression":
                        obj_node = func_node.child_by_field_name("object")
                        prop_node = func_node.child_by_field_name("property")
                        if obj_node and prop_node:
                            method_name = get_text(prop_node)
                            
                            if method_name not in self.BUILTIN_BLACKLIST:
                                # Try to resolve the object's type
                                # Case A: object is an identifier
                                if obj_node.type == "identifier":
                                    base_obj = get_text(obj_node)
                                    # Check if base_obj is in var_types (variable holding a class instance)
                                    if base_obj in var_types:
                                        type_name = var_types[base_obj]
                                        # Resolve type_name via imports or scope
                                        if type_name in realname_import:
                                            real_name, dist = realname_import[type_name]
                                            relation_mapping.append(
                                                UnClearRelation(
                                                    src=context_uri,
                                                    node_name=real_name,
                                                    dist=dist,
                                                    type="USES",
                                                    line_num=line_num,
                                                )
                                            )
                                        elif type_name in scope:
                                            relations.append(
                                                Relation(
                                                    src=context_uri,
                                                    dst=scope[type_name],
                                                    type="USES",
                                                    props={"line_num": line_num},
                                                )
                                            )
                                        else:
                                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                            relation_mapping.append(
                                                UnClearRelation(
                                                    src=context_uri,
                                                    node_name=type_name,
                                                    dist=package,
                                                    type="USES",
                                                    line_num=line_num,
                                                )
                                            )
                                    elif base_obj in realname_import:
                                        real_name, dist = realname_import[base_obj]
                                        relation_mapping.append(
                                            UnClearRelation(
                                                src=context_uri,
                                                node_name=real_name,
                                                dist=dist,
                                                type="USES",
                                                line_num=line_num,
                                            )
                                        )
                                    elif base_obj in scope:
                                        relations.append(
                                            Relation(
                                                src=context_uri,
                                                dst=scope[base_obj],
                                                type="USES",
                                                props={"line_num": line_num},
                                            )
                                        )
                                    else:
                                        # No resolution found – create unclear relation with base_obj
                                        package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                        relation_mapping.append(
                                            UnClearRelation(
                                                src=context_uri,
                                                node_name=base_obj,
                                                dist=package,
                                                type="USES",
                                                line_num=line_num,
                                            )
                                        )
                                
                                # Case B: object is a member expression itself (like this.service)
                                elif obj_node.type == "member_expression":
                                    # For something like this.service, the property is 'service'.
                                    # We need to know if 'service' is a field defined in the current class.
                                    # But we don't have class context here easily. However, we can look at the property
                                    # name and check if it's in var_types (field names are stored there).
                                    # Note: var_types maps variable names to types; for fields, we stored field_name -> type.
                                    # So we can use the property name as key.
                                    inner_obj = obj_node.child_by_field_name("object")
                                    inner_prop = obj_node.child_by_field_name("property")
                                    if inner_obj and inner_prop:
                                        # If inner_obj is 'this', then inner_prop is the field name
                                        if inner_obj.type == "this":
                                            field_name = get_text(inner_prop)
                                            if field_name in var_types:
                                                type_name = var_types[field_name]
                                                # Resolve type_name
                                                if type_name in realname_import:
                                                    real_name, dist = realname_import[type_name]
                                                    relation_mapping.append(
                                                        UnClearRelation(
                                                            src=context_uri,
                                                            node_name=real_name,
                                                            dist=dist,
                                                            type="USES",
                                                            line_num=line_num,
                                                        )
                                                    )
                                                elif type_name in scope:
                                                    relations.append(
                                                        Relation(
                                                            src=context_uri,
                                                            dst=scope[type_name],
                                                            type="USES",
                                                            props={"line_num": line_num},
                                                        )
                                                    )
                                                else:
                                                    package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                                    relation_mapping.append(
                                                        UnClearRelation(
                                                            src=context_uri,
                                                            node_name=type_name,
                                                            dist=package,
                                                            type="USES",
                                                            line_num=line_num,
                                                        )
                                                    )
                                            else:
                                                # field not found in var_types, fallback to unclear on field_name
                                                package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                                relation_mapping.append(
                                                    UnClearRelation(
                                                        src=context_uri,
                                                        node_name=field_name,
                                                        dist=package,
                                                        type="USES",
                                                        line_num=line_num,
                                                    )
                                                )
                                        else:
                                            # Other nested member expressions (e.g., config.api) – not handled in depth
                                            # Fallback to using the full object text as base
                                            base_obj = get_text(obj_node)
                                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                            relation_mapping.append(
                                                UnClearRelation(
                                                    src=context_uri,
                                                    node_name=base_obj,
                                                    dist=package,
                                                    type="USES",
                                                    line_num=line_num,
                                                )
                                            )
                                    else:
                                        # Malformed member expression? fallback
                                        base_obj = get_text(obj_node)
                                        package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                        relation_mapping.append(
                                            UnClearRelation(
                                                src=context_uri,
                                                node_name=base_obj,
                                                dist=package,
                                                type="USES",
                                                line_num=line_num,
                                            )
                                        )
                                else:
                                    # Object is something else (e.g., call expression result)
                                    # For now, ignore or create unclear with full text
                                    pass

            # 5. New expressions (new ClassName())
            elif node.type == "new_expression":
                constructor = node.child_by_field_name("constructor")
                if constructor:
                    line_num = node.start_point[0] + 1
                    class_name = get_text(constructor).split('(')[0]
                    
                    if class_name not in self.BUILTIN_BLACKLIST:
                        if class_name in realname_import:
                            real_name, dist = realname_import[class_name]
                            relation_mapping.append(
                                UnClearRelation(
                                    src=context_uri,
                                    node_name=real_name,
                                    dist=dist,
                                    type="USES",
                                    line_num=line_num,
                                )
                            )
                        elif class_name in scope:
                            relations.append(
                                Relation(
                                    src=context_uri,
                                    dst=scope.get(class_name),
                                    type="USES",
                                    props={"line_num": line_num},
                                )
                            )
                        else:
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            relation_mapping.append(
                                UnClearRelation(
                                    src=context_uri,
                                    node_name=class_name,
                                    dist=package,
                                    type="USES",
                                    line_num=line_num,
                                )
                            )

            # Update context for nested traversal
            child_context = context_uri
            if node.type == "function_declaration":
                f_name_node = node.child_by_field_name("name")
                if f_name_node:
                    f_name = get_text(f_name_node)
                    child_context = scope.get(f_name, context_uri)
            elif node.type in ("function", "function_expression"):  # function expressions
                f_name_node = node.child_by_field_name("name")
                if f_name_node:
                    f_name = get_text(f_name_node)
                    child_context = scope.get(f_name, context_uri)
                else:
                    # function_expression may hold a direct identifier child
                    f_name = None
                    if node.type == "function_expression":
                        for subchild in node.children:
                            if subchild.type == "identifier":
                                f_name = get_text(subchild)
                                break
                    if f_name:
                        child_context = scope.get(f_name, context_uri)
                    else:
                        child_context = context_uri  # anonymous functions keep same context
            elif node.type == "arrow_function":
                # Arrow functions are anonymous by syntax unless inferred from parent.
                child_context = context_uri  # anonymous functions keep same context
            elif node.type == "method_definition":
                m_name_node = node.child_by_field_name("name")
                if m_name_node:
                    m_name = get_text(m_name_node)
                    child_context = scope.get(m_name, context_uri)
            elif node.type in ("class_declaration", "class"):
                c_name_node = node.child_by_field_name("name")
                if c_name_node:
                    c_name = get_text(c_name_node)
                    child_context = scope.get(c_name, context_uri)

            for child in reversed(node.children):
                stack.append((child, child_context))
                
        return relation_mapping, relations, nodes

    def _extract_endpoint_path(self, call_node, get_text_fn) -> Optional[str]:
        """Extract endpoint path from call args, e.g. server.get('/users', handler)."""
        args = call_node.child_by_field_name("arguments")
        if not args:
            return None

        for arg in args.named_children:
            if arg.type in ("string", "template_string"):
                return get_text_fn(arg).strip("'\"`")
            # Express can use regex route paths. Keep raw text for traceability.
            if arg.type in ("regex", "regular_expression"):
                return get_text_fn(arg)

        return None

    def _has_javascript_implementation(self, node) -> bool:
        """Return True when a callable node has a concrete body/expression."""
        body = node.child_by_field_name("body")
        return body is not None

    def _is_inline_argument_callable(self, node) -> bool:
        """Return True when callable is an inline callback passed as call argument."""
        parent = node.parent
        if not parent:
            return False

        if parent.type == "arguments":
            return True

        if parent.type == "parenthesized_expression" and parent.parent and parent.parent.type == "arguments":
            return True

        return False

    def _should_skip_small_callable(self, node, explicit_name: Optional[str], is_endpoint: bool) -> bool:
        """Filter tiny anonymous inline callbacks to reduce graph noise."""
        if is_endpoint:
            return False
        if explicit_name:
            return False
        if node.type not in ("function", "function_expression", "arrow_function"):
            return False
        if not self._is_inline_argument_callable(node):
            return False

        body = node.child_by_field_name("body")
        if body is None:
            return False

        # Most noisy lambdas are expression-bodied callbacks: (x) => x.id == y
        if body.type != "statement_block":
            return True

        # Also skip tiny block callbacks like (x) => { return x.id == y; }
        statements = list(body.named_children)
        if len(statements) == 1 and statements[0].type in ("return_statement", "expression_statement"):
            span_lines = node.end_point[0] - node.start_point[0] + 1
            if span_lines <= 2:
                return True

        return False

    def _is_direct_route_callback(self, node, call_node) -> bool:
        """Return True only when node is directly passed as one of call arguments.

        This prevents nested lambdas inside an endpoint body from being treated as
        endpoints just because an ancestor call is server.get/server.post/etc.
        """
        args = call_node.child_by_field_name("arguments")
        if not args:
            return False

        # Fast path: direct argument node.
        if node in args.named_children:
            return True

        # Handle lightweight wrappers like parentheses around the callback argument.
        wrapper = node.parent
        if wrapper and wrapper in args.named_children and wrapper.type == "parenthesized_expression":
            return True

        return False

    def _check_is_endpoint(self, node, get_text_fn):
        """Check if function is an Express.js or similar framework endpoint handler.
        Returns (is_endpoint, http_method, url_path).
        """
        parent = node.parent
        
        while parent and parent.type != "program":
            # Check if parent is a call_expression (e.g., app.get(...))
            if parent.type == "call_expression":
                func_node = parent.child_by_field_name("function")
                if func_node and func_node.type == "member_expression":
                    prop_node = func_node.child_by_field_name("property")
                    if prop_node:
                        method_name = get_text_fn(prop_node).lower()
                        if method_name in ['get', 'post', 'put', 'delete', 'patch', 'all', 'use']:
                            if self._is_direct_route_callback(node, parent):
                                endpoint_path = self._extract_endpoint_path(parent, get_text_fn)
                                return True, method_name, endpoint_path
            
            parent = parent.parent
        
        return False, "", None