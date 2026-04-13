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

        Datetime escalationCutoff = Datetime.now().addSeconds(-30);

        // 1) Auto-assign pending alerts with no assigned patrol.
        List<Security_Alert__c> unassignedAlerts = [
            SELECT Id
            FROM Security_Alert__c
            WHERE Status__c = 'Pending'
                AND Assigned_To__c = null
                AND CreatedDate <= :escalationCutoff
        ];

        // 2) Escalate pending alerts that were assigned but not acknowledged in time.
        List<Security_Alert__c> assignedAlerts = [
            SELECT Id, Assigned_To__c, Assigned_Time__c, Status__c
            FROM Security_Alert__c
            WHERE Status__c = 'Pending'
                AND Assigned_To__c != null
                AND Assigned_Time__c <= :escalationCutoff
        ];

        List<Security_Alert__c> changedAlerts = new List<Security_Alert__c>();

        for (Security_Alert__c alert : unassignedAlerts) {
            Id leastBusyPatrol = getLeastBusyPatrolInternal(patrolUsers);
            if (leastBusyPatrol == null) {
                leastBusyPatrol = patrolUsers[0].Id;
            }

            alert.Assigned_To__c = leastBusyPatrol;
            alert.Assigned_Time__c = System.now();
            changedAlerts.add(alert);
            incrementWorkload(workload, leastBusyPatrol);
        }

        for (Security_Alert__c alert : assignedAlerts) {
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
            changedAlerts.add(alert);
            incrementWorkload(workload, nextAssignee);
        }

        if (!changedAlerts.isEmpty()) {
            update changedAlerts;
        }
    }

    private static void incrementWorkload(Map<Id, Integer> workload, Id patrolId) {
        if (!workload.containsKey(patrolId)) {
            workload.put(patrolId, 1);
        } else {
            workload.put(patrolId, workload.get(patrolId) + 1);
        }
    }

    private static Id getLeastBusyPatrolInternal(List<User> patrolUsers) {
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

        Id bestUser;
        Integer minWorkload = 2147483647;
        for (Id userId : workload.keySet()) {
            Integer count = workload.get(userId);
            if (count < minWorkload) {
                minWorkload = count;
                bestUser = userId;
            }
        }

        return bestUser;
    }
}