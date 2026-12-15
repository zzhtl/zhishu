// Patched for zhishu, see vendor/README.md in the zhishu repository. Upstream keeps a hash
// map of children in every node; for the 250 002-token XLM-RoBERTa vocabulary that took
// about 200 MB. Here the trie is one array of small nodes in breadth-first order, the
// children of a node next to each other and sorted by label, and a lookup binary-searches
// them. It finds the same children for the same labels, so tokenization is unchanged.
use std::collections::VecDeque;
use std::convert::TryFrom;

#[derive(Default)]
pub struct TrieBuilder<Label> {
    root: BuildNode<Label>,
    /// Nodes below the root.
    nodes: usize,
}

struct BuildNode<Label> {
    is_leaf: bool,
    /// Sorted by label.
    children: Vec<(Label, BuildNode<Label>)>,
}

impl<Label> Default for BuildNode<Label> {
    fn default() -> Self {
        Self {
            is_leaf: false,
            children: Vec::new(),
        }
    }
}

impl<Label: Ord + Copy + Default> TrieBuilder<Label> {
    pub fn push(&mut self, element: &[Label]) {
        let mut node = &mut self.root;
        for label in element.iter() {
            let index = match node.children.binary_search_by(|(other, _)| other.cmp(label)) {
                Ok(index) => index,
                Err(index) => {
                    node.children.insert(index, (*label, BuildNode::default()));
                    self.nodes += 1;
                    index
                }
            };
            node = &mut node.children[index].1;
        }
        node.is_leaf = true;
    }

    pub fn build(self) -> Trie<Label> {
        let mut nodes = Vec::with_capacity(self.nodes + 1);
        nodes.push(FlatNode {
            label: Label::default(),
            is_leaf: self.root.is_leaf,
            first: 0,
            count: 0,
        });
        let mut queue = VecDeque::from([(&self.root, 0)]);
        while let Some((node, index)) = queue.pop_front() {
            let first = nodes.len();
            for (label, child) in &node.children {
                queue.push_back((child, nodes.len()));
                nodes.push(FlatNode {
                    label: *label,
                    is_leaf: child.is_leaf,
                    first: 0,
                    count: 0,
                });
            }
            nodes[index].first = u32::try_from(first).expect("the trie has fewer than 2^32 nodes");
            nodes[index].count = u32::try_from(node.children.len()).expect("a node has fewer than 2^32 children");
        }
        Trie { nodes }
    }
}

/// A node of `Trie`: its children are the `count` nodes from index `first`.
#[derive(Clone)]
struct FlatNode<Label> {
    label: Label,
    is_leaf: bool,
    first: u32,
    count: u32,
}

#[derive(Clone)]
pub struct Trie<Label> {
    /// The root first, then breadth-first.
    nodes: Vec<FlatNode<Label>>,
}

impl<Label: Ord + Copy> Trie<Label> {
    pub fn common_prefix_search<T>(&self, iterator: T) -> TrieIterator<'_, Label, T>
    where
        T: Iterator<Item = Label>,
    {
        TrieIterator {
            trie: self,
            node: 0,
            prefix: vec![],
            iterator,
        }
    }
}

pub struct TrieIterator<'a, Label, T> {
    trie: &'a Trie<Label>,
    node: usize,
    prefix: Vec<Label>,
    iterator: T,
}

impl<Label, T> Iterator for TrieIterator<'_, Label, T>
where
    Label: Ord + Copy,
    T: Iterator<Item = Label>,
{
    type Item = Vec<Label>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let label = self.iterator.next()?;
            self.prefix.push(label);
            let node = &self.trie.nodes[self.node];
            let first = node.first as usize;
            let children = &self.trie.nodes[first..first + node.count as usize];
            let index = children.binary_search_by(|child| child.label.cmp(&label)).ok()?;
            self.node = first + index;
            if self.trie.nodes[self.node].is_leaf {
                return Some(self.prefix.clone());
            }
        }
    }
}

impl<Label: Default> Default for Trie<Label> {
    fn default() -> Self {
        Self {
            nodes: vec![FlatNode {
                label: Label::default(),
                is_leaf: false,
                first: 0,
                count: 0,
            }],
        }
    }
}
