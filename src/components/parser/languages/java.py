from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.components.parser.base import ParserBase, ParserResult
import re
from tree_sitter import Language, Parser
import tree_sitter_java as tsjava
from typing import List, Dict, Tuple
from src.core.config import Settings


class JavaParser(ParserBase):
    
    # Filter out common built-ins to keep the KG focused on project logic
    BUILTIN_BLACKLIST = {
        'System', 'String', 'Integer', 'Boolean', 'Double', 'Float', 'Long',
        'Object', 'Class', 'Math', 'StringBuilder', 'StringBuffer', 'Arrays',
        'Collections', 'List', 'ArrayList', 'HashMap', 'HashSet', 'Map', 'Set',
        'Exception', 'RuntimeException', 'Throwable', 'Thread', 'Runnable',
        'Optional', 'Stream', 'Collectors', 'println', 'print', 'printf',
        'toString', 'equals', 'hashCode', 'getClass', 'notify', 'notifyAll', 'wait'
    }
    
    def __init__(self, config: Settings):
        super().__init__(config)

    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        try:
            JAVA_LANGUAGE = Language(tsjava.language())
            parser = Parser(JAVA_LANGUAGE)
            bytes_content = content.encode("utf8")
            tree = parser.parse(bytes_content)

            def get_text(node):
                return bytes_content[node.start_byte:node.end_byte].decode("utf8")

            nodes: List[Node] = []
            relations: List[Relation] = []
            field_types: Dict[str, str] = {}
            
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

            file_signature_snippet = self._strip_java_implementations(content, keep_type_members=False)

            nodes.append(Node(
                uri=file_uri, repo_id=self.repo_id, name=name, kind=NodeKind("FILE"),
                file_path=file_path, language="java", code_snippet=file_signature_snippet,
                code_hash=self.compute_code_hash(file_signature_snippet)
            ))

            # --- Pass 1: Node Discovery & Structural Hierarchy ---
            # This pass builds the "CONTAINS" tree (File -> Class -> Method)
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
                            # Update base path for methods inside this class
                            nonlocal class_base_path
                            class_base_path = class_base_paths.get(c_name, "")
                            class_code = get_text(child)
                            class_signature_snippet = self._strip_java_implementations(class_code, keep_type_members=True)
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("CLASS"),
                                file_path=file_path, language="java", code_snippet=class_signature_snippet,
                                code_hash=self.compute_code_hash(class_signature_snippet),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[c_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle interface declarations
                    elif child.type == "interface_declaration":
                        i_name_node = child.child_by_field_name("name")
                        if i_name_node:
                            i_name = get_text(i_name_node)
                            current_uri = self._make_stable_uri(file_path=file_path, kind="INTERFACE", name=i_name)
                            current_name = i_name
                            interface_code = get_text(child)
                            interface_signature_snippet = self._strip_java_implementations(interface_code, keep_type_members=True)
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=i_name, kind=NodeKind("INTERFACE"),
                                file_path=file_path, language="java", code_snippet=interface_signature_snippet,
                                code_hash=self.compute_code_hash(interface_signature_snippet),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[i_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle enum declarations
                    elif child.type == "enum_declaration":
                        e_name_node = child.child_by_field_name("name")
                        if e_name_node:
                            e_name = get_text(e_name_node)
                            current_uri = self._make_stable_uri(file_path=file_path, kind="CLASS", name=e_name)
                            current_name = e_name
                            enum_code = get_text(child)
                            enum_signature_snippet = self._strip_java_implementations(enum_code, keep_type_members=True)
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=e_name, kind=NodeKind("CLASS"),
                                file_path=file_path, language="java", code_snippet=enum_signature_snippet,
                                code_hash=self.compute_code_hash(enum_signature_snippet),
                                metadata={"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            ))
                            local_scope[e_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                        
                    # Handle method declarations
                    elif child.type == "method_declaration":
                        # Skip abstract/interface method declarations: they have no implementation body
                        # or are members of an interface and should not become executable-function nodes.
                        if "#INTERFACE:" in parent_uri:
                            continue
                        if child.child_by_field_name("body") is None:
                            continue
                        is_abstract_method = False
                        for mod_container in child.children:
                            if mod_container.type == "modifiers":
                                for mod in mod_container.children:
                                    if mod.type == "abstract":
                                        is_abstract_method = True
                                        break
                                if is_abstract_method:
                                    break
                        if is_abstract_method:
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
                                # Combine base path from parent class @RequestMapping with method path
                                full_url = (class_base_path.rstrip('/') + '/' + (ep_url or '').lstrip('/')) if ep_url else class_base_path
                                full_url = full_url or None
                                metadata["http_method"] = method.upper()
                                if full_url:
                                    metadata["url"] = full_url
                            
                            params = self._extract_java_params(child, get_text)
                            if params:
                                metadata["parameters"] = params
                            
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=disp_name, kind=NodeKind(kind),
                                file_path=file_path, language="java", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata=metadata
                            ))
                            local_scope[m_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    
                    # Handle constructor declarations
                    elif child.type == "constructor_declaration":
                        c_name_node = child.child_by_field_name("name")
                        if c_name_node:
                            c_name = get_text(c_name_node)
                            unique_name = f"{parent_name}.{c_name}" if parent_name else c_name
                            current_uri = self._make_stable_uri(file_path=file_path, kind="FUNCTION", name=unique_name)
                            params = self._extract_java_params(child, get_text)
                            metadata = {"start_line": child.start_point[0] + 1, "end_line": child.end_point[0] + 1}
                            if params:
                                metadata["parameters"] = params
                            nodes.append(Node(
                                uri=current_uri, repo_id=self.repo_id, name=c_name, kind=NodeKind("FUNCTION"),
                                file_path=file_path, language="java", code_snippet=get_text(child),
                                code_hash=self.compute_code_hash(get_text(child)),
                                metadata=metadata
                            ))
                            local_scope[c_name] = current_uri
                            relations.append(Relation(src=parent_uri, dst=current_uri, type="CONTAINS"))
                    elif child.type == "field_declaration":
                        type_node = child.child_by_field_name("type")
                        if not type_node:
                            continue
                        # Get base type (strip generics, e.g., List<String> → List)
                        type_text = get_text(type_node)
                        base_type = type_text.split('<')[0].strip()

                        # Skip primitives – they don't produce useful relations
                        if base_type in {'int', 'boolean', 'byte', 'char', 'short',
                                        'float', 'double', 'long', 'void'}:
                            continue

                        # Find all variable declarators (there may be several)
                        for grandchild in child.children:
                            if grandchild.type == "variable_declarator":
                                name_node = grandchild.child_by_field_name("name")
                                if name_node:
                                    field_name = get_text(name_node)
                                    field_types[field_name] = base_type


                    discover_nodes(child, current_uri, current_name)

            # Collect class-level base paths from @RequestMapping before node discovery
            class_base_paths: Dict[str, str] = {}

            def collect_class_base_paths(node):
                """Walk top-level class declarations and collect @RequestMapping base paths."""
                for child in node.children:
                    if child.type == "class_declaration":
                        cn_node = child.child_by_field_name("name")
                        if cn_node:
                            c_name = bytes_content[cn_node.start_byte:cn_node.end_byte].decode("utf8")
                            for sub in child.children:
                                if sub.type == "modifiers":
                                    for mod in sub.children:
                                        if mod.type in ("marker_annotation", "annotation"):
                                            mod_text = bytes_content[mod.start_byte:mod.end_byte].decode("utf8").lower()
                                            if "requestmapping" in mod_text:
                                                path = self._extract_annotation_path(mod, lambda n: bytes_content[n.start_byte:n.end_byte].decode("utf8"))
                                                if path:
                                                    class_base_paths[c_name] = path
                        collect_class_base_paths(child)

            collect_class_base_paths(tree.root_node)

            class_base_path = ""

            discover_nodes(tree.root_node, file_uri, "")

            # --- Pass 2: Logic & Dependency Extraction ---
            unclear_relations, extra_relations = self._extract_logic_relations(tree.root_node, file_uri, get_text, name, local_scope, field_types)
            
            relations.extend(extra_relations)
            
            return ParserResult(nodes=nodes, relations=relations, unclear_relations=unclear_relations)

        except Exception as e:
            print(f"Error: {e}")
            pass

    def _strip_java_implementations(self, source_code: str, keep_type_members: bool = True) -> str:
        """Strip Java implementations while preserving signatures.

        - keep_type_members=True: preserve type members; strip method/ctor bodies.
        - keep_type_members=False: collapse class/interface/enum bodies for file-level snippets.
        """
        try:
            java_language = Language(tsjava.language())
            parser = Parser(java_language)
            source_bytes = source_code.encode("utf8")
            tree = parser.parse(source_bytes)

            replacements: List[Tuple[int, int, bytes]] = []
            stack = [tree.root_node]

            while stack:
                node = stack.pop()
                if not keep_type_members and node.type in ("class_declaration", "interface_declaration", "enum_declaration"):
                    body = node.child_by_field_name("body")
                    if body is not None:
                        replacements.append((body.start_byte, body.end_byte, b"{}"))
                        continue
                elif node.type in ("method_declaration", "constructor_declaration"):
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

    def _extract_logic_relations(self, root_node, file_uri, get_text, file_name, scope, field_types):
        stack = [(root_node, file_uri)]
        realname_import = {}  # alias -> (real_name, module_dist)
        relation_mapping = []
        relations = []
        
        # Extract file_path from file_uri for constructing URIs
        file_path = file_uri.split('#')[0].replace(f'repo://{self.repo_id}/', '')

        while stack:
            node, context_uri = stack.pop()

            # 1. Inheritance (extends) and Interface Implementation (implements)
            if node.type == "class_declaration":
                class_name_node = node.child_by_field_name("name")
                if class_name_node:
                    class_name = get_text(class_name_node)
                    # Construct class URI directly to avoid constructor name collision in scope
                    context_uri = self._make_stable_uri(file_path, "CLASS", class_name)
                    
                    # Handle superclass (extends)
                    superclass = node.child_by_field_name("superclass")
                    if superclass:
                        # superclass node is a type node, extract the identifier
                        for child in superclass.children:
                            if child.type in ("type_identifier", "generic_type"):
                                base_name = get_text(child).split('<')[0].strip()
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
                                break
                    
                    # Handle interfaces (implements)
                    interfaces = node.child_by_field_name("interfaces")
                    if interfaces:
                        for child in interfaces.children:
                            if child.type == "type_list":
                                for type_child in child.children:
                                    if type_child.type in ("type_identifier", "generic_type"):
                                        iface_name = get_text(type_child).split('<')[0].strip()
                                        if iface_name in realname_import:
                                            real_name, dist = realname_import[iface_name]
                                            relation_mapping.append(
                                                UnClearRelation(src=context_uri, node_name=real_name, dist=dist, type="IMPLEMENTS")
                                            )
                                        elif iface_name in scope:
                                            relations.append(Relation(src=context_uri, dst=scope.get(iface_name), type="IMPLEMENTS"))
                                        else:
                                            # Not imported and not in scope - assume same package
                                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                                            relation_mapping.append(
                                                UnClearRelation(src=context_uri, node_name=iface_name, dist=package, type="IMPLEMENTS")
                                            )

            # Handle interface extension
            elif node.type == "interface_declaration":
                iface_name_node = node.child_by_field_name("name")
                if iface_name_node:
                    iface_name = get_text(iface_name_node)
                    # Construct interface URI directly
                    context_uri = self._make_stable_uri(file_path, "INTERFACE", iface_name)
                    
                    # Handle extends for interfaces - extends_interfaces is not a named field
                    for child in node.children:
                        if child.type == "extends_interfaces":
                            # Check for type_list wrapper or direct type identifiers
                            for type_node in child.children:
                                if type_node.type in ("type_identifier", "generic_type"):
                                    base_name = get_text(type_node).split('<')[0].strip()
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
                                elif type_node.type == "type_list":
                                    for type_child in type_node.children:
                                        if type_child.type in ("type_identifier", "generic_type"):
                                            base_name = get_text(type_child).split('<')[0].strip()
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

            # 2. Imports
            elif node.type == "import_declaration":
                # Extract the full import path
                import_text = get_text(node)
                # Remove 'import' keyword, semicolon, and whitespace
                import_path = import_text.replace('import', '').replace(';', '').strip()
                
                # Check for static imports
                is_static = 'static' in import_path
                if is_static:
                    import_path = import_path.replace('static', '').strip()
                
                # Split by dots to get package path and class name
                parts = import_path.split('.')
                if parts:
                    class_name = parts[-1]
                    package_path = '.'.join(parts[:-1])
                    
                    # Handle wildcard imports
                    if class_name != '*':
                        realname_import[class_name] = (class_name, package_path)

            # 3. Method Invocations
            elif node.type == "method_invocation":
                method_name_node = node.child_by_field_name("name")
                object_node = node.child_by_field_name("object")
                
                if method_name_node:
                    line_num = node.start_point[0] + 1
                    method_name = get_text(method_name_node)
                    
                    if method_name not in self.BUILTIN_BLACKLIST:
                        # If there's an object, check if it's a known type
                        if object_node:
                            obj_text = get_text(object_node)
                            # Get the base identifier (before any dots or method calls)
                            base_obj = obj_text.split('.')[0].split('(')[0]
                            
                            if base_obj in realname_import:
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
                                        dst=scope.get(base_obj),
                                        type="USES",
                                        props={"line_num": line_num},
                                    )
                                )
                            
                            elif base_obj in field_types:
                                type_name = field_types[base_obj]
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
                                    # Assume same package as current file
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

                        else:
                            # Direct method call - check local scope
                            if method_name in scope:
                                relations.append(
                                    Relation(
                                        src=context_uri,
                                        dst=scope.get(method_name),
                                        type="USES",
                                        props={"line_num": line_num},
                                    )
                                )

            # 4. Object Creation (new ClassName())
            elif node.type == "object_creation_expression":
                type_node = node.child_by_field_name("type")
                if type_node:
                    line_num = node.start_point[0] + 1
                    type_name = get_text(type_node).split('<')[0].strip()
                    
                    if type_name not in self.BUILTIN_BLACKLIST:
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
                                    dst=scope.get(type_name),
                                    type="USES",
                                    props={"line_num": line_num},
                                )
                            )

            # 5. Parameter type dependencies (method/constructor → param type class)
            if node.type in ("method_declaration", "constructor_declaration"):
                name_node = node.child_by_field_name("name")
                if name_node:
                    member_name = get_text(name_node)
                    member_uri = scope.get(member_name, context_uri)
                    for param in self._extract_java_params(node, get_text):
                        type_name = param.get("type")
                        if not type_name or type_name in self.BUILTIN_BLACKLIST:
                            continue
                        if type_name in realname_import:
                            real_name, dist = realname_import[type_name]
                            relation_mapping.append(
                                UnClearRelation(src=member_uri, node_name=real_name, dist=dist, type="USES")
                            )
                        elif type_name in scope:
                            relations.append(Relation(src=member_uri, dst=scope[type_name], type="USES"))
                        else:
                            package = '.'.join(file_path.split('/')[:-1]).replace('/', '.')
                            relation_mapping.append(
                                UnClearRelation(src=member_uri, node_name=type_name, dist=package, type="USES")
                            )

            # Update context for nested traversal
            child_context = context_uri
            if node.type == "method_declaration":
                m_name_node = node.child_by_field_name("name")
                if m_name_node:
                    m_name = get_text(m_name_node)
                    child_context = scope.get(m_name, context_uri)
            elif node.type == "constructor_declaration":
                c_name_node = node.child_by_field_name("name")
                if c_name_node:
                    c_name = get_text(c_name_node)
                    child_context = scope.get(c_name, context_uri)
            elif node.type in ("class_declaration", "interface_declaration", "enum_declaration"):
                name_node = node.child_by_field_name("name")
                if name_node:
                    c_name = get_text(name_node)
                    child_context = scope.get(c_name, context_uri)

            for child in reversed(node.children):
                stack.append((child, child_context))
                
        return relation_mapping, relations

    def _extract_java_params(self, method_node, get_text_fn) -> list:
        """Extract parameters from a Java method or constructor node.
        Returns a list of dicts: [{"name": "id", "type": "Long"}, ...]
        """
        params = []
        formal_params = method_node.child_by_field_name("parameters")
        if not formal_params:
            return params
        for child in formal_params.children:
            if child.type == "formal_parameter":
                type_node = child.child_by_field_name("type")
                name_node = child.child_by_field_name("name")
                if name_node:
                    entry = {"name": get_text_fn(name_node)}
                    if type_node:
                        entry["type"] = get_text_fn(type_node).split('<')[0].strip()
                    params.append(entry)
            elif child.type == "spread_parameter":  # varargs: int... nums
                # spread_parameter layout: <type> '...' <variable_declarator_id>
                type_node = None
                name_node = None
                for sub in child.children:
                    if sub.type in ("type_identifier", "integral_type", "floating_point_type",
                                    "boolean_type", "array_type", "generic_type"):
                        type_node = sub
                    elif sub.type == "variable_declarator_id":
                        name_node = sub
                if name_node:
                    entry = {"name": get_text_fn(name_node), "variadic": True}
                    if type_node:
                        entry["type"] = get_text_fn(type_node).split('<')[0].strip() + "[]"
                    params.append(entry)
        return params

    def _extract_annotation_path(self, annotation_node, get_text_fn) -> str:
        """Extract the path/value string from an annotation's argument list."""
        for child in annotation_node.children:
            if child.type == "annotation_argument_list":
                for arg in child.children:
                    if arg.type == "string_literal":
                        # @GetMapping("/path")
                        val = get_text_fn(arg)
                        return val.strip('"').strip("'")
                    elif arg.type == "element_value_pair":
                        # @RequestMapping(value = "/path") or @RequestMapping(path = "/path")
                        key_node = arg.child_by_field_name("key")
                        val_node = arg.child_by_field_name("value")
                        if key_node and get_text_fn(key_node) in ("value", "path") and val_node:
                            val = get_text_fn(val_node)
                            return val.strip('"').strip("'")
        # marker_annotation or annotation with no args — no explicit path
        return ""

    def _check_is_endpoint(self, node, get_text_fn):
        """Check if method has REST endpoint annotations (Spring, JAX-RS, etc.).
        Returns (is_endpoint, http_method, url_path).
        """
        # Check for annotations on the method itself
        for child in node.children:
            if child.type == "modifiers":
                for mod in child.children:
                    if mod.type == "marker_annotation" or mod.type == "annotation":
                        text = get_text_fn(mod).lower()
                        # Spring annotations
                        for p in ['getmapping', 'postmapping', 'putmapping', 'deletemapping', 'patchmapping', 'requestmapping']:
                            if p in text:
                                method = p.replace('mapping', '')
                                url = self._extract_annotation_path(mod, get_text_fn)
                                if method == 'request':
                                    # Try to extract method from RequestMapping
                                    if 'get' in text:
                                        return True, 'get', url
                                    elif 'post' in text:
                                        return True, 'post', url
                                    elif 'put' in text:
                                        return True, 'put', url
                                    elif 'delete' in text:
                                        return True, 'delete', url
                                    return True, 'get', url  # Default to GET
                                return True, method, url
                        # JAX-RS annotations
                        for p in ['@get', '@post', '@put', '@delete', '@patch']:
                            if p in text:
                                # JAX-RS uses a separate @Path annotation; try to find it
                                url = self._extract_annotation_path(mod, get_text_fn)
                                return True, p.replace('@', ''), url
        return False, "", None
