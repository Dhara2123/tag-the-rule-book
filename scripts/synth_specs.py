"""Content specs for the synthetic taxonomies. Pure data, no logic."""
from __future__ import annotations

# Area rows: code|label|actor|verbs (;-sep)|objects (;-sep)
# Groups: (L1 code, L1 label, [area rows])

AREAS_A = [
    ("OBL", "Obligations of creditors", [
        "DISC|Disclosure|The creditor|shall provide;shall deliver|the consumer with the loan estimate;the consumer with the closing disclosure",
        "NOTC|Notice|The creditor|shall send;shall furnish|the consumer a notice of adverse action;the consumer a notice of changes in terms",
        "UNDW|Underwriting|The creditor|shall verify;shall document|the consumer's repayment ability;the consumer's income and assets",
        "SERV|Servicing|The servicer|shall credit;shall apply|each periodic payment to the consumer's account;payments received to principal and interest",
        "REPT|Reporting|The creditor|shall submit;shall file|the annual loan data report to the Bureau;the quarterly portfolio report",
    ]),
    ("PRH", "Prohibited practices", [
        "STER|Steering|The loan originator|shall not steer;shall not direct|the consumer toward a loan with less favorable terms;the consumer to a transaction that increases the originator's compensation",
        "DISK|Discrimination|The creditor|shall not discriminate against;shall not treat differently|any applicant on a prohibited basis;an applicant because the applicant receives public assistance income",
        "ABUS|Abusive practices|The covered person|shall not engage in;shall not use|any abusive act or practice in connection with the loan;unfair or deceptive practices toward borrowers",
        "KICK|Kickbacks|The settlement service provider|shall not give;shall not accept|any fee or thing of value pursuant to an agreement to refer business;an unearned portion of a settlement charge",
        "PREP|Prepayment penalties|The creditor|shall not impose;shall not charge|a prepayment penalty on a qualified mortgage;any penalty for paying the loan before maturity",
    ]),
    ("RGT", "Consumer rights", [
        "RESC|Rescission|The consumer|may rescind;has the right to rescind|the transaction;a credit transaction secured by the consumer's principal dwelling",
        "DISP|Disputes|The consumer|may dispute;may assert|a billing error in writing;a claim or defense against the card issuer",
        "ACCS|Access to information|The consumer|may request;may obtain|a copy of the appraisal;access to the information in the consumer's file",
        "CANC|Cancellation|The consumer|may cancel;may terminate|the credit insurance;the optional debt cancellation contract",
        "CORR|Error correction|The creditor|shall correct;shall investigate|a billing error asserted by the consumer;an alleged error in the consumer's account",
    ]),
    ("GOV", "Governance and controls", [
        "COMP|Compliance program|The institution|shall maintain;shall establish|a written compliance program;written policies and procedures for consumer protection",
        "TRNG|Training|The institution|shall provide;shall conduct|training to employees who handle applications;compliance training for loan originators",
        "VEND|Vendor oversight|The institution|shall oversee;shall monitor|its service providers;the activities of third-party vendors",
        "RECD|Recordkeeping|The institution|shall maintain;shall preserve|records of each application;records demonstrating compliance with this part",
        "AUDT|Audit|The institution|shall conduct;shall commission|an independent audit of its compliance function;a review of its lending practices",
    ]),
    ("ENF", "Enforcement and liability", [
        "PENL|Penalties|A person that violates this part|shall be subject to;is liable for|a civil money penalty;a penalty for each day of violation",
        "REME|Remedies|The court|may award;may order|actual damages to the consumer;restitution to affected consumers",
        "INSP|Inspection|The Bureau|may inspect;may examine|the books and records of the institution;the premises of a covered person",
        "SUPV|Supervision|The supervisory agency|shall supervise;shall review|the institution's compliance management system;the institution's complaint handling process",
        "LIAB|Assignee liability|An assignee of the loan|shall be liable for;shall be subject to|the claims the consumer could assert against the creditor;violations apparent on the face of the disclosure",
    ]),
    ("MKT", "Marketing and advertising", [
        "ADVT|Advertising|The creditor|shall ensure that;shall confirm that|each advertisement for credit is accurate;any advertised credit terms are actually available",
        "SOLC|Solicitation|The creditor|may make;shall conduct|a prescreened offer of credit;a direct mail solicitation",
        "PROM|Promotional rates|The card issuer|shall describe;shall honor|a promotional annual percentage rate;the introductory rate offered in the solicitation",
        "TRIG|Trigger terms|The advertiser|shall state;shall include|the terms that trigger additional disclosures;the amount of the downpayment in the advertisement",
        "ENDR|Endorsements|The creditor|shall review;shall supervise|testimonials used in its marketing;endorsements made on its behalf",
    ]),
]

FACETS_A = [
    # code, label suffix, definition, synonyms, phrases
    ("TIMING", "timing requirement",
     "Requirement fixing when or by what deadline an action must be taken.",
     ["deadline", "time limit", "when to act", "time period"],
     ["without unreasonable delay", "as soon as reasonably practicable", "promptly after the obligation arises",
      "at the time the obligation is triggered"],
     {
         "BDAY": ("Business-day deadline", "Deadline expressed in business days after a triggering event.",
                  ["business day deadline", "working days"],
                  ["not later than the {ord} business day after {event}", "within {n} business days of {event}",
                   "no later than {n} business days following {event}"]),
         "CDAY": ("Calendar-day deadline", "Deadline expressed in calendar days after a triggering event.",
                  ["calendar day deadline", "days after event"],
                  ["within {n} calendar days after {event}", "no later than {n} days following {event}"]),
         "PRIOR": ("Advance-timing requirement", "Action required before a specified event or milestone.",
                   ["prior to", "in advance of"],
                   ["before {event}", "at least {n} days before {event}"]),
     }),
    ("CONTENT", "content requirement",
     "Requirement specifying the information or elements a communication or record must contain.",
     ["required contents", "required information", "must include"],
     ["including {item}, {item2}, and {item3}", "that clearly states {item} and {item2}", "containing {item} together with {item2}"],
     {}),
    ("FORM", "form and format requirement",
     "Requirement governing the form, format, clarity or presentation of a communication.",
     ["format", "presentation", "plain language", "conspicuous"],
     ["in writing in a form that the consumer may keep", "in a clear and conspicuous manner using plain language",
      "on a separate document that is segregated from other materials"],
     {}),
    ("DELIVERY", "delivery method requirement",
     "Requirement concerning the channel or method by which something must be delivered.",
     ["method of delivery", "means of delivery", "transmission channel"],
     ["by mail, by hand delivery, or by electronic means", "by delivering it to the consumer's last known address",
      "through the consumer's designated electronic channel"],
     {}),
    ("EXCPT", "exception",
     "Circumstances in which the requirement does not apply or may be waived.",
     ["exemption", "carve-out", "waiver", "does not apply"],
     ["except where the consumer has waived the requirement in writing", "unless the transaction is exempt under paragraph (c) of this section",
      "other than in the case of a bona fide personal financial emergency"],
     {}),
    ("RETEN", "retention requirement",
     "Requirement to keep records or evidence for a minimum period.",
     ["record retention", "keep records", "preservation period"],
     ["and shall retain evidence of compliance for not less than {n} years",
      "and shall preserve a copy for a period of {n} years after {event2}"],
     {}),
    ("FEES", "fee limitation",
     "Limits on charges, fees or amounts that may be imposed on the consumer.",
     ["fee cap", "charge limit", "permitted fees"],
     ["and shall not charge a fee exceeding {amt}", "without imposing any charge on the consumer beyond the amount permitted by this section"],
     {}),
    ("CONSENT", "consent requirement",
     "Requirement to obtain the consumer's agreement or authorization before acting.",
     ["authorization", "opt-in", "agreement of the consumer"],
     ["only after obtaining the consumer's express written consent", "provided that the consumer has affirmatively agreed to the arrangement"],
     {}),
]

NOVEL_A = [
    ("LANGUAGE", "language access requirement",
     "provided in the language in which the transaction was negotiated"),
    ("SIGNOFF", "officer sign-off requirement",
     "bearing the signature of an authorized officer of the institution"),
    ("ACCESSIBLE", "accessibility requirement",
     "in a format that is accessible to a consumer with a disability"),
]

EVENTS_A = [
    "the creditor receives the consumer's written application", "the consumer submits a request",
    "the account is opened", "the transaction is consummated", "the consumer notifies the creditor of the error",
    "the creditor determines that the application is complete", "the rate lock expires", "the consumer signs the note",
]
ITEMS_A = [
    "the amount financed", "the annual percentage rate", "the identity of the creditor", "the total of payments",
    "the right to cancel", "a statement of the consumer's rights", "the finance charge", "the payment schedule",
    "the loan term", "a toll-free telephone number", "the name of the servicer", "the itemization of settlement charges",
]
EVENTS2_A = ["the loan is paid in full", "the account is closed", "the final action is taken", "the transaction is consummated"]
AMTS_A = ["$25", "$50", "$75", "three percent of the amount financed", "one percent of the loan amount"]

# --- Taxonomy B (surprise stand-in): privacy, AML, cyber ---

AREAS_B = [
    ("PRV", "Personal data processing", [
        "Data collection|The controller|shall collect;shall process|personal data of data subjects;special categories of personal data",
        "Privacy notices|The controller|shall provide;shall publish|a privacy notice to data subjects;information about the purposes of processing",
        "Data subject requests|The controller|shall respond to;shall honour|a request from a data subject;a request for erasure of personal data",
        "Profiling|The controller|shall assess;shall document|the impact of profiling on data subjects;the logic of automated decision-making",
        "Data minimisation|The controller|shall limit;shall restrict|the personal data processed to what is necessary;the categories of data collected",
    ]),
    ("AML", "Anti-money laundering", [
        "Transaction monitoring|The reporting institution|shall monitor;shall screen|customer transactions for suspicious activity;transfers above the reporting amount",
        "Suspicious activity reports|The reporting institution|shall file;shall submit|a suspicious activity report;a report on unusual transactions to the financial intelligence unit",
        "Sanctions screening|The institution|shall screen;shall block|customers against sanctions lists;transactions involving designated persons",
        "Wire transfers|The originating institution|shall include;shall transmit|originator information with the wire transfer;beneficiary information with the payment instruction",
        "Cash transactions|The institution|shall report;shall record|each cash transaction;currency deposits made at any branch",
    ]),
    ("CYB", "Cybersecurity", [
        "Access control|The firm|shall restrict;shall review|logical access to critical systems;privileged accounts on production servers",
        "Encryption|The firm|shall encrypt;shall protect|sensitive data held on portable devices;customer records stored in the cloud",
        "Vulnerability management|The firm|shall identify;shall remediate|vulnerabilities in internet-facing systems;weaknesses found during penetration tests",
        "Logging and monitoring|The firm|shall record;shall retain|security events on critical systems;administrator activity logs",
        "Incident planning|The firm|shall maintain;shall rehearse|a cyber incident response plan;recovery procedures for critical services",
    ]),
    ("BRC", "Breach response", [
        "Breach detection|The entity|shall detect;shall identify|unauthorised access to personal data;security incidents affecting customer information",
        "Breach notification|The entity|shall notify;shall inform|the supervisory authority of a personal data breach;affected individuals of the breach",
        "Containment|The entity|shall contain;shall isolate|compromised systems;the source of the intrusion",
        "Forensic review|The entity|shall commission;shall complete|a forensic investigation of the incident;a root cause analysis",
        "Remediation|The entity|shall implement;shall track|corrective actions following the incident;lessons learned from the breach",
    ]),
    ("OUT", "Outsourcing and third parties", [
        "Provider selection|The firm|shall assess;shall perform|due diligence on prospective service providers;a risk assessment before engaging a supplier",
        "Outsourcing agreements|The firm|shall conclude;shall maintain|a written outsourcing agreement;contractual terms with each material supplier",
        "Subcontracting|The service provider|shall not engage;shall disclose|a subcontractor;its use of fourth parties",
        "Exit planning|The firm|shall prepare;shall test|an exit strategy for each critical outsourcing;transition arrangements for a failed provider",
        "Concentration risk|The firm|shall measure;shall report|its dependence on a single provider;concentration of critical services",
    ]),
    ("CDD", "Customer due diligence", [
        "Identity verification|The institution|shall verify;shall obtain|the identity of each customer;government-issued identification from the customer",
        "Beneficial ownership|The institution|shall identify;shall record|the beneficial owners of a legal entity customer;each person holding a controlling interest",
        "Customer risk rating|The institution|shall assign;shall review|a risk rating to each customer;the risk profile of each relationship",
        "Enhanced due diligence|The institution|shall apply;shall conduct|enhanced measures to high-risk customers;additional inquiry for politically exposed persons",
        "Ongoing review|The institution|shall refresh;shall update|customer information on a periodic basis;due diligence files for existing customers",
    ]),
    ("GVN", "Governance and accountability", [
        "Board oversight|The board of directors|shall approve;shall oversee|the risk management framework;the institution's compliance function",
        "Designated officer|The institution|shall appoint;shall designate|a senior officer responsible for compliance;a data protection officer",
        "Policies|The institution|shall adopt;shall maintain|written policies approved by senior management;procedures implementing this regulation",
        "Staff training|The institution|shall deliver;shall provide|role-specific training to staff;refresher training to relevant employees",
        "Management information|The institution|shall produce;shall present|periodic management information on compliance;key risk indicators to senior management",
    ]),
    ("REP", "Regulatory reporting", [
        "Periodic returns|The firm|shall submit;shall file|a periodic return to the regulator;the annual regulatory report",
        "Event reporting|The firm|shall report;shall disclose|material events to the regulator;significant changes in its business",
        "Attestations|The firm|shall provide;shall furnish|a compliance attestation;a statement of accuracy of reported data",
        "Data quality|The firm|shall validate;shall reconcile|the data in its regulatory reports;reported figures against its books",
        "Regulator requests|The firm|shall respond to;shall cooperate with|information requests from the regulator;an on-site inspection",
    ]),
]

FACETS_B = [
    ("THRESH", "threshold trigger", "Quantitative threshold or trigger that brings the obligation into effect.",
     ["trigger amount", "materiality threshold", "limit"],
     ["where the aggregate amount equals or exceeds {amt}", "once the number of affected individuals exceeds {n}",
      "for any amount above the prescribed threshold of {amt}"], {}),
    ("DEADL", "notification deadline", "When a report, notice or response must be made.",
     ["reporting deadline", "time limit", "turnaround"],
     ["without undue delay", "promptly and in any event as soon as practicable"],
     {
         "HRS": ("Deadline in hours", "Deadline expressed in hours from becoming aware of an event.",
                 ["hour-based deadline"],
                 ["within {n} hours of becoming aware of the event", "no later than {n} hours after detection"]),
         "DAYS": ("Deadline in days", "Deadline expressed in days from a stated date.",
                  ["day-based deadline"],
                  ["within {n} days of the date of detection", "no later than {n} days after the request is received"]),
     }),
    ("CONSNT", "consent requirement", "Need for the individual's prior agreement before acting.",
     ["opt-in", "permission", "authorisation"],
     ["only where the data subject has given explicit, informed and revocable consent",
      "subject to the prior opt-in agreement of the individual"], {}),
    ("RETLIM", "retention limit", "Maximum period for which information may be kept.",
     ["storage limitation", "deletion", "retention period"],
     ["and shall delete it once it is no longer necessary for the stated purpose",
      "and shall not keep it longer than {n} years after the relationship ends"], {}),
    ("ACCSS", "access right", "Entitlement of an individual to see or obtain information held.",
     ["right of access", "copy of data", "disclosure to individual"],
     ["and shall allow the individual to obtain a copy free of charge",
      "and shall give the person access to the information held about them"], {}),
    ("SAFEG", "safeguard standard", "Required technical or organisational protective measures.",
     ["security measures", "controls", "protection standard"],
     ["using appropriate technical and organisational measures", "applying industry-standard encryption at rest and in transit"], {}),
    ("THIRD", "third-party flow-down", "Requirement to impose obligations on processors or subcontractors.",
     ["flow-down", "processor obligations", "contractual pass-through"],
     ["and shall require every processor to comply with equivalent obligations by written contract",
      "and shall flow these requirements down to each subcontractor"], {}),
    ("XBORD", "cross-border restriction", "Restrictions on transferring data or activity to other jurisdictions.",
     ["international transfer", "third-country transfer", "data localisation"],
     ["and shall not transfer it outside the jurisdiction without an adequacy decision",
      "except where appropriate safeguards apply to transfers to third countries"], {}),
    ("AUDIT", "audit and testing", "Periodic independent review or testing of effectiveness.",
     ["independent review", "effectiveness testing", "assurance"],
     ["and shall test the effectiveness of these measures at least annually",
      "subject to independent review by an external auditor every {n} years"], {}),
    ("ESCAL", "escalation requirement", "Obligation to escalate matters to senior management or the board.",
     ["senior management reporting", "board reporting", "escalation"],
     ["and shall escalate any exception to senior management without delay",
      "with material matters reported to the board of directors"], {}),
    ("DOCUM", "documentation requirement", "Obligation to keep a written record of decisions or activities.",
     ["written record", "register", "documented basis"],
     ["and shall document the basis for each decision in a written record",
      "and shall keep a register describing each activity"], {}),
]

NOVEL_B = [
    ("ATTEST", "officer attestation requirement",
     "accompanied by an attestation signed by the chief executive officer"),
    ("HUMANREV", "human review requirement",
     "where the decision is made solely by automated means, with a right to human review"),
    ("PUBLISH", "public disclosure requirement",
     "published on the entity's publicly accessible website"),
]

EVENTS_B = [
    "the entity becomes aware of the incident", "the request is received", "the relationship is established",
    "the transaction is executed", "the review is completed",
]
ITEMS_B = ["the nature of the breach", "the categories of data affected", "the contact point for enquiries", "the likely consequences"]
AMTS_B = ["10,000 euro", "the equivalent of 15,000 euro", "5,000 units of local currency"]

BOILERPLATE = [
    "Nothing in this section shall be construed to limit the authority of the Bureau under any other provision of law.",
    "[Reserved]",
    "This section shall be read together with the other provisions of this part.",
    "The provisions of this paragraph are severable. If any provision is held invalid, the remainder shall not be affected.",
    "See the commentary to this section for further guidance.",
    "For purposes of this paragraph, references to a section include its subsections.",
    "Subject to the foregoing, this part shall be interpreted in a manner consistent with its purposes.",
    "The Director may issue such guidance as is necessary to carry out the purposes of this part.",
    "Paragraph (d) of this section is reserved for future use.",
    "Headings in this part are for convenience of reference only.",
]
