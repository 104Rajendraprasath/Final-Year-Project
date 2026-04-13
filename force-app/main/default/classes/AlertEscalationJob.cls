public class AlertEscalationJob implements Schedulable {
    public void execute(SchedulableContext sc) {
        List<User> patrolUsers = [
            SELECT Id
            FROM User
            WHERE Profile.Name = 'Standard Platform User' AND IsActive = true
            ORDER BY Name
        ];

        if (patrolUsers.isEmpty()) {
            return;
        }

        Map<Id, Integer> workload = new Map<Id, Integer>();
        for (User patrol : patrolUsers) {
            workload.put(patrol.Id, 0);
        }

        for (AggregateResult ar : [
            SELECT Assigned_To__c userId, COUNT(Id) cnt
            FROM Security_Alert__c
            WHERE Status__c NOT IN ('Resolved', 'False Alarm')
                AND Assigned_To__c != null
            GROUP BY Assigned_To__c
        ]) {
            Id userId = (Id) ar.get('userId');
            Integer count = (Integer) ar.get('cnt');
            if (workload.containsKey(userId)) {
                workload.put(userId, count);
            }
        }

        Datetime escalationCutoff = Datetime.now().addSeconds(-10);
        List<Security_Alert__c> alerts = [
            SELECT Id, Status__c, CreatedDate, Assigned_To__c, Assigned_Time__c
            FROM Security_Alert__c
            WHERE Status__c NOT IN ('Acknowledged', 'Resolved', 'False Alarm', 'Escalated')
                AND Assigned_To__c != null
                AND Assigned_Time__c <= :escalationCutoff
        ];

        List<Security_Alert__c> escalatedAlerts = new List<Security_Alert__c>();

        for (Security_Alert__c alert : alerts) {
            alert.Status__c = 'Escalated';

            Id currentAssignee = alert.Assigned_To__c;
            Id nextAssignee = null;
            Integer minWorkload = 2147483647;

            for (Id patrolId : workload.keySet()) {
                if (patrolId == currentAssignee) {
                    continue;
                }
                Integer count = workload.get(patrolId);
                if (count < minWorkload) {
                    minWorkload = count;
                    nextAssignee = patrolId;
                }
            }

            if (nextAssignee == null) {
                nextAssignee = patrolUsers[0].Id;
            }

            alert.Assigned_To__c = nextAssignee;
            alert.Assigned_Time__c = System.now();
            workload.put(nextAssignee, workload.get(nextAssignee) + 1);
            escalatedAlerts.add(alert);
        }

        if (!escalatedAlerts.isEmpty()) {
            update escalatedAlerts;
        }
    }
}