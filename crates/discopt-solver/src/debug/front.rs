//! Who a session talks to: a program over newline-delimited JSON, or a person at a
//! terminal ([`editor`](super::editor) reads their lines).

use super::paint::Line;
use super::session::Reply;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{BufRead, Write};

/// Something to do, with the name that a program gave it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Command {
    pub(crate) text: String,
    pub(crate) id: Value,
}

impl Command {
    /// One that no program waits for.
    pub(crate) fn own(text: impl Into<String>) -> Command {
        Command {
            text: text.into(),
            id: Value::Null,
        }
    }

    /// A line of a program: `"step"`, `{"cmd": "print", "args": ["gap"], "id": 1}`, or the
    /// command as it is. `Err` has the id, if the line has one.
    fn read(line: &str) -> Result<Command, Value> {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            return Ok(Command::own(line));
        };
        let id = value.get("id").cloned().unwrap_or_default();
        let word = |v: &Value| match v {
            Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        let text = match (&value, value.get("cmd")) {
            (Value::String(s), _) => s.clone(),
            (Value::Object(o), Some(Value::String(cmd))) => {
                let args = o.get("args").and_then(Value::as_array);
                let args = args.into_iter().flatten().map(word);
                std::iter::once(cmd.clone())
                    .chain(args)
                    .collect::<Vec<_>>()
                    .join(" ")
            }
            _ => return Err(id),
        };
        Ok(Command { text, id })
    }

    /// Whether it is for a solve that runs, and not for its next pause.
    fn is_urgent(&self) -> bool {
        let words: Vec<&str> = self.text.split_whitespace().collect();
        matches!(words[..], ["pause"] | ["progress"])
    }
}

/// See the module.
pub(crate) trait Front {
    /// The first pause: who this is, and what it can do.
    fn hello(&mut self, hello: &Value);
    /// The solve pauses.
    fn paused(&mut self, event: &Value, lines: &[Line]);
    /// The next command, once there is one; `None` if nobody is there any more. `complete`
    /// gives what the last word of a line can be.
    fn read(&mut self, complete: &dyn Fn(&str) -> Vec<String>) -> Option<Command>;
    fn answer(&mut self, to: &Command, reply: &Reply);
    /// Something that is no answer and no pause.
    fn tell(&mut self, event: &Value);
    /// A command that came from a script.
    fn echo(&mut self, command: &Command);
    /// A command that came while the solve runs, and that does not wait for a pause.
    fn meanwhile(&mut self) -> Option<Command>;
    /// Whether pictures are drawn with the answer.
    fn draws(&self) -> bool;
    /// Whether it hears of a command while the solve runs.
    fn overhears(&self) -> bool {
        false
    }
}

/// A way to a program, by lines of text.
pub trait Talk {
    /// The next line, once there is one; `None` when the other side has gone.
    fn next(&mut self) -> Option<String>;
    /// A line that is there already.
    fn waiting(&mut self) -> Option<String> {
        None
    }
    /// Whether [`waiting`](Self::waiting) can find a line. If not, `pause` only comes to
    /// a solve that pauses anyway.
    fn overhears(&self) -> bool {
        false
    }
    /// Say one line. `false` when the other side has gone.
    fn say(&mut self, line: &str) -> bool;
}

/// A person who is reached through text alone: a notebook, or a program's own window.
pub trait Screen {
    /// The next line they type, once there is one; `None` when they have gone.
    fn ask(&mut self, prompt: &str) -> Option<String>;
    /// Show one line.
    fn show(&mut self, line: &str);
}

/// Where a solve stands, for a [`Guide`].
#[derive(Clone, Debug, Default)]
pub struct Stand {
    /// The event of a pause as `discopt-dbg/1` has it: a JSON object.
    pub event: String,
    /// The columns of the search, the first time that it stands somewhere: its variables.
    /// The numbers of columns in the event go by them.
    pub names: Option<Vec<String>>,
    /// Bounds of these columns in the node in hand; NaN for one that presolve took out.
    pub domain: Option<(Vec<f64>, Vec<f64>)>,
    /// The point of its relaxation.
    pub point: Option<Vec<f64>>,
}

/// A program that decides by itself where a solve pauses. It is asked at every checkpoint of
/// the searches, those aside that only help another one, and once after the solve.
pub trait Guide {
    /// The solve stands here. `run` does a command and gives the answer: a JSON object with
    /// `ok`, `output` and `data`. The solve goes on afterwards; `false` ends it.
    fn at(&mut self, stand: Stand, run: &mut dyn FnMut(&str) -> String) -> bool;
}

/// [`Talk`] over standard input and output.
pub struct Lines {
    #[cfg(not(target_family = "wasm"))]
    from: std::sync::mpsc::Receiver<String>,
}

impl Lines {
    /// Read lines from now on.
    pub fn new() -> Lines {
        #[cfg(not(target_family = "wasm"))]
        {
            let (to, from) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                for line in std::io::stdin().lock().lines() {
                    if line.is_err() || to.send(line.unwrap_or_default()).is_err() {
                        break;
                    }
                }
            });
            Lines { from }
        }
        #[cfg(target_family = "wasm")]
        Lines {}
    }
}

impl Default for Lines {
    fn default() -> Self {
        Lines::new()
    }
}

impl Talk for Lines {
    #[cfg(not(target_family = "wasm"))]
    fn next(&mut self) -> Option<String> {
        self.from.recv().ok()
    }

    #[cfg(target_family = "wasm")]
    fn next(&mut self) -> Option<String> {
        std::io::stdin().lock().lines().next()?.ok()
    }

    #[cfg(not(target_family = "wasm"))]
    fn waiting(&mut self) -> Option<String> {
        self.from.try_recv().ok()
    }

    fn overhears(&self) -> bool {
        cfg!(not(target_family = "wasm"))
    }

    fn say(&mut self, line: &str) -> bool {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{line}").and_then(|()| out.flush()).is_ok()
    }
}

/// The protocol `discopt-dbg/1`.
pub(crate) struct Json<T> {
    talk: T,
    /// Lines that came while the solve ran, for its next pause.
    later: VecDeque<String>,
    gone: bool,
}

impl<T: Talk> Json<T> {
    pub(crate) fn new(talk: T) -> Self {
        Json {
            talk,
            later: VecDeque::new(),
            gone: false,
        }
    }

    fn say(&mut self, event: &Value) {
        if !self.gone && !self.talk.say(&event.to_string()) {
            self.gone = true;
        }
    }

    /// The command of a line. One that is none is answered here.
    fn command(&mut self, line: &str) -> Option<Command> {
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        match Command::read(line) {
            Ok(command) => Some(command),
            Err(id) => {
                self.say(&json!({
                    "event": "result", "request_id": id, "ok": false,
                    "output": [format!("malformed command: {line}")], "data": null,
                }));
                None
            }
        }
    }
}

impl<T: Talk> Front for Json<T> {
    fn hello(&mut self, hello: &Value) {
        self.say(hello);
    }

    fn paused(&mut self, event: &Value, lines: &[Line]) {
        let mut event = event.clone();
        event["text"] = lines
            .iter()
            .map(Line::plain)
            .filter(|l| !l.is_empty())
            .collect();
        event["waiting"] = json!(true);
        self.say(&event);
    }

    fn read(&mut self, _: &dyn Fn(&str) -> Vec<String>) -> Option<Command> {
        while !self.gone {
            let line = match self.later.pop_front() {
                Some(line) => line,
                None => self.talk.next()?,
            };
            if let Some(command) = self.command(&line) {
                return Some(command);
            }
        }
        None
    }

    fn answer(&mut self, to: &Command, reply: &Reply) {
        self.say(&json!({
            "event": "result",
            "request_id": to.id,
            "command": to.text,
            "ok": !reply.failed,
            "output": reply.lines.iter().map(Line::plain).collect::<Vec<_>>(),
            "data": reply.data,
            // Whether the solve goes on, so that the next event is a pause or the end.
            "resumed": reply.go.is_some(),
        }));
    }

    fn tell(&mut self, event: &Value) {
        self.say(event);
    }

    fn echo(&mut self, _: &Command) {}

    fn meanwhile(&mut self) -> Option<Command> {
        while let Some(line) = self.talk.waiting() {
            self.later.push_back(line);
        }
        let urgent = |l: &String| Command::read(l.trim()).is_ok_and(|c| c.is_urgent());
        let at = self.later.iter().position(urgent)?;
        let line = self.later.remove(at)?;
        self.command(&line)
    }

    fn draws(&self) -> bool {
        false
    }

    fn overhears(&self) -> bool {
        self.talk.overhears()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_a_command_in_three_ways() {
        let read = |l| Command::read(l).map(|c| (c.text, c.id));
        assert_eq!(read("print gap"), Ok(("print gap".into(), Value::Null)));
        assert_eq!(read("\"step 3\""), Ok(("step 3".into(), Value::Null)));
        let line = r#"{"cmd": "print", "args": ["node", 0], "id": "a7"}"#;
        assert_eq!(read(line), Ok(("print node 0".into(), json!("a7"))));
        assert_eq!(read(r#"{"id": 5}"#), Err(json!(5)));
        assert_eq!(read("[1]"), Err(Value::Null));
    }

    struct Fixed(VecDeque<&'static str>, Vec<String>);

    impl Talk for Fixed {
        fn next(&mut self) -> Option<String> {
            self.0.pop_front().map(str::to_string)
        }

        fn waiting(&mut self) -> Option<String> {
            self.next()
        }

        fn say(&mut self, line: &str) -> bool {
            self.1.push(line.into());
            true
        }
    }

    /// What is sent ahead waits for the next pause, except for a wish to pause.
    #[test]
    fn only_a_pause_does_not_wait() {
        let sent = ["info", "quit", "{\"cmd\": \"pause\", \"id\": 1}", "step"];
        let mut front = Json::new(Fixed(sent.into(), Vec::new()));
        let pause = front.meanwhile().unwrap();
        assert_eq!((pause.text.as_str(), pause.id), ("pause", json!(1)));
        assert_eq!(front.meanwhile(), None);
        let none = |_: &str| Vec::new();
        let rest: Vec<String> = std::iter::from_fn(|| front.read(&none).map(|c| c.text)).collect();
        assert_eq!(rest, ["info", "quit", "step"]);
    }
}
