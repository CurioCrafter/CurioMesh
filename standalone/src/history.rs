// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Undo, redo and jumping back to any earlier step. Going back and doing something else keeps the steps that were
//! undone: they stay in the list, so nothing is lost.

pub struct Step<T> {
    pub label: String,
    pub state: T,
    before: Option<usize>, // the step this one was made from
    after: Option<usize>,  // the step redo goes to: the last one made from here, or undone to here
}

pub struct History<T> {
    steps: Vec<Step<T>>, // in the order they were made
    at: usize,
}

impl<T> Default for History<T> {
    fn default() -> Self {
        History { steps: Vec::new(), at: 0 }
    }
}

impl<T> History<T> {
    pub fn steps(&self) -> &[Step<T>] {
        &self.steps
    }

    /// The step shown now (its index), if there is any.
    pub fn at(&self) -> Option<usize> {
        (!self.steps.is_empty()).then_some(self.at)
    }

    pub fn now(&self) -> Option<&Step<T>> {
        self.steps.get(self.at)
    }

    pub fn push(&mut self, label: impl Into<String>, state: T) {
        let (before, new) = (self.at(), self.steps.len());
        if let Some(b) = before {
            self.steps[b].after = Some(new);
        }
        self.steps.push(Step { label: label.into(), state, before, after: None });
        self.at = new;
    }

    pub fn can_undo(&self) -> bool {
        self.now().is_some_and(|s| s.before.is_some())
    }

    pub fn can_redo(&self) -> bool {
        self.now().is_some_and(|s| s.after.is_some())
    }

    /// Back to the step the current one was made from.
    pub fn undo(&mut self) -> Option<&Step<T>> {
        let before = self.now()?.before?;
        self.steps[before].after = Some(self.at);
        self.at = before;
        self.now()
    }

    pub fn redo(&mut self) -> Option<&Step<T>> {
        self.at = self.now()?.after?;
        self.now()
    }

    /// To any step in the list.
    pub fn jump(&mut self, to: usize) -> Option<&Step<T>> {
        if to >= self.steps.len() {
            return None;
        }
        self.at = to;
        self.now()
    }

    /// Forget the oldest step that isn't the current one. False when there is none.
    pub fn drop_oldest(&mut self) -> bool {
        if self.steps.len() < 2 {
            return false;
        }
        let gone = usize::from(self.at == 0);
        let step = self.steps.remove(gone);
        let less = |i: usize| if i > gone { i - 1 } else { i };
        for s in &mut self.steps {
            // what was made from the forgotten step now follows from what that one was made from
            s.before = if s.before == Some(gone) { step.before } else { s.before }.map(less);
            s.after = if s.after == Some(gone) { step.after } else { s.after }.map(less);
        }
        self.at = less(self.at);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undone_steps_stay_and_redo_follows_the_last_way_taken() {
        let mut h = History::default();
        assert!(h.undo().is_none() && h.redo().is_none() && h.now().is_none() && !h.drop_oldest());
        for n in 0..4 {
            h.push(n.to_string(), n);
        }
        h.undo();
        assert_eq!(h.undo().unwrap().state, 1);
        h.push("other", 9); // 2 and 3 are undone, not lost
        assert_eq!(h.steps().len(), 5);
        assert!(!h.can_redo());
        assert_eq!(h.undo().unwrap().state, 1);
        assert_eq!(h.redo().unwrap().state, 9);
        assert_eq!(h.jump(3).unwrap().state, 3);
        assert_eq!(h.undo().unwrap().state, 2);
        assert_eq!(h.undo().unwrap().state, 1);
        assert_eq!(h.redo().unwrap().state, 2); // back along the way it came
    }

    #[test]
    fn forgetting_the_oldest_keeps_the_rest_linked() {
        let mut h = History::default();
        for n in 0..4 {
            h.push(n.to_string(), n);
        }
        assert!(h.drop_oldest()); // 0 goes
        assert_eq!((h.steps().len(), h.now().unwrap().state), (3, 3));
        h.undo();
        assert_eq!(h.undo().unwrap().state, 1);
        assert!(h.undo().is_none());
        assert!(h.drop_oldest()); // 1 is the current one: 2 goes, and 3 now follows 1
        assert_eq!(h.redo().unwrap().state, 3);
        assert_eq!(h.undo().unwrap().state, 1);
        assert!(h.drop_oldest() && !h.drop_oldest());
        assert_eq!(h.now().unwrap().state, 1);
    }
}
